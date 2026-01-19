#!/usr/bin/env python3
"""CLI tool to compare multiple AI agent SDKs."""

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import httpx
import logfire
import typer
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

# Configure Logfire with auto-instrumentation
# Set send_to_logfire='if-token-present' to work without auth during development
# To enable cloud logging, run: logfire auth && logfire projects use <project>
# Or set LOGFIRE_TOKEN env variable
logfire.configure(
    send_to_logfire="if-token-present",
    service_name="agent-compare",
    scrubbing=False,
    console=logfire.ConsoleOptions(min_log_level="debug", verbose=True),
)
logfire.instrument_httpx()  # Instrument all httpx clients (covers Manus API calls)
logfire.instrument_openai()  # Instrument OpenAI SDK calls
logfire.instrument_openai_agents()  # Instrument OpenAI agents framework

# Claude Agent SDK instrumentation via Langsmith OTEL
# Requires: pip install 'langsmith[claude-agent-sdk,otel]'
# Note: Only ClaudeSDKClient is instrumented, not the top-level query() function
os.environ.setdefault("LANGSMITH_OTEL_ENABLED", "true")
os.environ.setdefault("LANGSMITH_OTEL_ONLY", "true")
os.environ.setdefault("LANGSMITH_TRACING", "true")
try:
    from langsmith.integrations.claude_agent_sdk import configure_claude_agent_sdk

    configure_claude_agent_sdk()
except ImportError:
    pass  # langsmith not installed

app = typer.Typer(help="Compare multiple AI agent SDKs on the same input.")


class AgentResult(BaseModel):
    """Result from an agent call."""

    agent_name: str
    success: bool
    raw_response: dict[str, Any] | None = None
    text_response: str | None = None
    error: str | None = None


async def call_claude_agent(prompt: str) -> AgentResult:
    """Call Claude Agent SDK."""
    if not os.getenv("ANTHROPIC_API_KEY"):
        return AgentResult(
            agent_name="claude_agent", success=False, error="ANTHROPIC_API_KEY not set"
        )

    try:
        from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient, ResultMessage

        result_text = ""
        raw_messages = []

        async with ClaudeSDKClient(
            options=ClaudeAgentOptions(
                allowed_tools=["WebSearch", "WebFetch"],
            )
        ) as client:
            await client.query(prompt)
            async for message in client.receive_response():
                raw_messages.append(str(message))
                if isinstance(message, ResultMessage):
                    result_text = getattr(message, "result", "") or ""

        return AgentResult(
            agent_name="claude_agent",
            success=True,
            raw_response={"messages": raw_messages},
            text_response=result_text,
        )
    except Exception as e:
        return AgentResult(
            agent_name="claude_agent",
            success=False,
            error=str(e),
        )


async def call_openai_agent(prompt: str) -> AgentResult:
    """Call OpenAI Agents SDK."""
    if not os.getenv("OPENAI_API_KEY"):
        return AgentResult(
            agent_name="openai_agent", success=False, error="OPENAI_API_KEY not set"
        )

    try:
        from agents import Agent, Runner

        agent = Agent(name="Assistant")
        result = await Runner.run(agent, prompt)

        return AgentResult(
            agent_name="openai_agent",
            success=True,
            raw_response={"final_output": result.final_output},
            text_response=result.final_output,
        )
    except Exception as e:
        return AgentResult(
            agent_name="openai_agent",
            success=False,
            error=str(e),
        )


async def call_parallel_task(prompt: str) -> AgentResult:
    """Call Parallel Task API."""
    api_key = os.getenv("PARALLEL_API_KEY")
    if not api_key:
        return AgentResult(
            agent_name="parallel_task", success=False, error="PARALLEL_API_KEY not set"
        )

    try:
        from parallel import Parallel

        client = Parallel(api_key=api_key)

        loop = asyncio.get_event_loop()
        task_run = await loop.run_in_executor(
            None,
            lambda: client.task_run.create(input=prompt, processor="base"),
        )

        # Use result() which blocks until completion (with timeout)
        run_result = await loop.run_in_executor(
            None,
            lambda: client.task_run.result(task_run.run_id, api_timeout=120),
        )

        # Convert output to dict if it's a Pydantic model (TaskRunJsonOutput)
        output = run_result.output
        if hasattr(output, "model_dump"):
            output = output.model_dump()
        elif hasattr(output, "content"):
            # Fall back to just the content if model_dump not available
            output = output.content

        # Extract text response from content if available
        text_response = str(run_result.output)
        if hasattr(run_result.output, "content") and isinstance(
            run_result.output.content, dict
        ):
            text_response = str(run_result.output.content.get("output", text_response))

        return AgentResult(
            agent_name="parallel_task",
            success=True,
            raw_response={
                "run_id": task_run.run_id,
                "output": output,
            },
            text_response=text_response,
        )
    except Exception as e:
        return AgentResult(
            agent_name="parallel_task",
            success=False,
            error=str(e),
        )


async def call_perplexity_pro(prompt: str) -> AgentResult:
    """Call Perplexity Pro Search API."""
    api_key = os.getenv("PERPLEXITY_API_KEY")
    if not api_key:
        return AgentResult(
            agent_name="perplexity_pro",
            success=False,
            error="PERPLEXITY_API_KEY not set",
        )

    try:
        from perplexity import Perplexity

        client = Perplexity(api_key=api_key)

        # Pro Search requires streaming and search_type="pro"
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: client.chat.completions.create(
                model="sonar-pro",
                messages=[{"role": "user", "content": prompt}],
                stream=True,
                web_search_options={"search_type": "pro"},
            ),
        )

        # Collect streamed response
        text_parts = []
        for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                text_parts.append(chunk.choices[0].delta.content)
        text = "".join(text_parts)

        return AgentResult(
            agent_name="perplexity_pro",
            success=True,
            raw_response={"streamed": True},
            text_response=text,
        )
    except Exception as e:
        return AgentResult(
            agent_name="perplexity_pro",
            success=False,
            error=str(e),
        )


async def call_google_adk(prompt: str) -> AgentResult:
    """Call Google ADK."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return AgentResult(
            agent_name="google_adk", success=False, error="GOOGLE_API_KEY not set"
        )

    try:
        from google.adk.agents import Agent
        from google.adk.runners import Runner
        from google.adk.sessions import InMemorySessionService
        from google.adk.tools.google_search_tool import google_search
        from google.genai import types

        agent = Agent(
            name="search_agent",
            model="gemini-2.0-flash",
            tools=[google_search],
        )

        session_service = InMemorySessionService()
        session = await session_service.create_session(
            app_name="agent_compare",
            user_id="user",
        )

        runner = Runner(
            agent=agent,
            app_name="agent_compare",
            session_service=session_service,
        )

        content = types.Content(
            role="user",
            parts=[types.Part.from_text(text=prompt)],
        )

        result_text = ""
        raw_events = []

        async for event in runner.run_async(
            user_id="user",
            session_id=session.id,
            new_message=content,
        ):
            raw_events.append(str(event))
            if event.is_final_response():
                if event.content and event.content.parts:
                    result_text = event.content.parts[0].text

        return AgentResult(
            agent_name="google_adk",
            success=True,
            raw_response={"events": raw_events},
            text_response=result_text,
        )
    except Exception as e:
        return AgentResult(
            agent_name="google_adk",
            success=False,
            error=str(e),
        )


async def run_all_agents(prompt: str) -> list[AgentResult]:
    """Run all agents concurrently."""
    tasks = [
        call_claude_agent(prompt),
        call_openai_agent(prompt),
        call_parallel_task(prompt),
        call_perplexity_pro(prompt),
        call_google_adk(prompt),
    ]
    return await asyncio.gather(*tasks)


def save_results(results: list[AgentResult], input_file: Path) -> None:
    """Save results to files in the same directory as input."""
    output_dir = input_file.parent
    stem = input_file.stem

    for result in results:
        try:
            json_path = output_dir / f"{result.agent_name}_{stem}.json"
            json_data = {
                "agent_name": result.agent_name,
                "success": result.success,
                "raw_response": result.raw_response,
                "error": result.error,
            }
            json_path.write_text(json.dumps(json_data, indent=2))

            if result.text_response:
                md_path = output_dir / f"{result.agent_name}_{stem}.md"
                md_path.write_text(result.text_response)

            status = "+" if result.success else "x"
            msg = result.error if result.error else "OK"
            typer.echo(f"{status} {result.agent_name}: {msg}")
        except Exception as e:
            typer.echo(f"! {result.agent_name}: Failed to save - {e}")


@app.command()
def main(
    input_file: Path = typer.Argument(
        ...,
        help="Path to input file to provide as context",
        exists=True,
        readable=True,
    ),
) -> None:
    """Compare multiple AI agent SDKs on the same input file."""
    content = input_file.read_text()
    typer.echo(f"Read {len(content)} characters from {input_file}")

    typer.echo("\nCalling agents...")
    results = asyncio.run(run_all_agents(content))

    typer.echo("\nSaving results...")
    save_results(results, input_file.resolve())

    typer.echo("\nDone!")


if __name__ == "__main__":
    app()
