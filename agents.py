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
    service_name="anatole-slim",
    scrubbing=False,
    console=logfire.ConsoleOptions(min_log_level="debug", verbose=True),
)
logfire.instrument_httpx()  # Instrument all httpx clients (covers Manus API calls)
logfire.instrument_openai()  # Instrument OpenAI SDK calls
try:
    logfire.instrument_openai_agents()  # Instrument OpenAI agents framework
except ImportError:
    pass  # Circular import due to this file being named agents.py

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
        from parallel_web import Parallel

        client = Parallel(api_key=api_key)

        loop = asyncio.get_event_loop()
        task_run = await loop.run_in_executor(
            None,
            lambda: client.task_run.create(input=prompt, processor="base"),
        )

        for _ in range(60):
            await asyncio.sleep(2)
            status_result = await loop.run_in_executor(
                None, lambda: client.task_run.retrieve(task_run.run_id)
            )

            if status_result.status == "completed":
                return AgentResult(
                    agent_name="parallel_task",
                    success=True,
                    raw_response={
                        "run_id": task_run.run_id,
                        "result": status_result.result,
                    },
                    text_response=str(status_result.result),
                )
            elif status_result.status in ("failed", "cancelled"):
                return AgentResult(
                    agent_name="parallel_task",
                    success=False,
                    error=f"Task {status_result.status}",
                )

        return AgentResult(
            agent_name="parallel_task",
            success=False,
            error="Task timed out",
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
        from google.adk.tools import google_search
        from google.genai import types

        agent = Agent(
            name="search_agent",
            model="gemini-2.0-flash",
            tools=[google_search],
        )

        session_service = InMemorySessionService()
        session = session_service.create_session(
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
            parts=[types.Part.from_text(prompt)],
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


async def call_manus_api(prompt: str) -> AgentResult:
    """Call Manus API."""
    api_key = os.getenv("MANUS_API_KEY")
    if not api_key:
        return AgentResult(
            agent_name="manus_api", success=False, error="MANUS_API_KEY not set"
        )

    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                "https://open.manus.im/v1/tasks",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={"task": prompt},
                timeout=30.0,
            )
            response.raise_for_status()
            task_data = response.json()
            task_id = task_data.get("task_id") or task_data.get("id")

            for _ in range(120):
                await asyncio.sleep(2)
                result_response = await client.get(
                    f"https://open.manus.im/v1/tasks/{task_id}",
                    headers={"Authorization": f"Bearer {api_key}"},
                    timeout=30.0,
                )
                result_response.raise_for_status()
                result_data = result_response.json()

                status = result_data.get("status", "").lower()
                if status in ("completed", "done", "success"):
                    text = result_data.get("result") or result_data.get("output") or ""
                    if isinstance(text, dict):
                        text = json.dumps(text, indent=2)
                    return AgentResult(
                        agent_name="manus_api",
                        success=True,
                        raw_response=result_data,
                        text_response=str(text),
                    )
                elif status in ("failed", "error", "cancelled"):
                    return AgentResult(
                        agent_name="manus_api",
                        success=False,
                        raw_response=result_data,
                        error=f"Task {status}: {result_data.get('error', '')}",
                    )

            return AgentResult(
                agent_name="manus_api",
                success=False,
                error="Task timed out",
            )
    except Exception as e:
        return AgentResult(
            agent_name="manus_api",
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
        call_manus_api(prompt),
    ]
    return await asyncio.gather(*tasks)


def save_results(results: list[AgentResult], input_file: Path) -> None:
    """Save results to files in the same directory as input."""
    output_dir = input_file.parent
    stem = input_file.stem

    for result in results:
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
