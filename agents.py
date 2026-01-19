#!/usr/bin/env python3
"""CLI tool to compare multiple AI agent SDKs."""

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import httpx
import typer
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

app = typer.Typer(help="Compare multiple AI agent SDKs on the same input.")


class AgentResult(BaseModel):
    """Result from an agent call."""
    agent_name: str
    success: bool
    raw_response: dict[str, Any] | None = None
    text_response: str | None = None
    error: str | None = None


async def call_claude_agent(prompt: str, client: httpx.AsyncClient) -> AgentResult:
    """Call Claude Agent SDK via API."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return AgentResult(
            agent_name="claude_agent",
            success=False,
            error="ANTHROPIC_API_KEY not set"
        )

    try:
        response = await client.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": "claude-sonnet-4-20250514",
                "max_tokens": 4096,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=120.0,
        )
        response.raise_for_status()
        data = response.json()
        text = data.get("content", [{}])[0].get("text", "")
        return AgentResult(
            agent_name="claude_agent",
            success=True,
            raw_response=data,
            text_response=text,
        )
    except Exception as e:
        return AgentResult(
            agent_name="claude_agent",
            success=False,
            error=str(e),
        )


async def call_openai_agent(prompt: str, client: httpx.AsyncClient) -> AgentResult:
    """Call OpenAI Agents SDK via API."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return AgentResult(
            agent_name="openai_agent",
            success=False,
            error="OPENAI_API_KEY not set"
        )

    try:
        response = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 4096,
            },
            timeout=120.0,
        )
        response.raise_for_status()
        data = response.json()
        text = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        return AgentResult(
            agent_name="openai_agent",
            success=True,
            raw_response=data,
            text_response=text,
        )
    except Exception as e:
        return AgentResult(
            agent_name="openai_agent",
            success=False,
            error=str(e),
        )


async def call_parallel_task(prompt: str, client: httpx.AsyncClient) -> AgentResult:
    """Call Parallel Task API."""
    api_key = os.getenv("PARALLEL_API_KEY")
    if not api_key:
        return AgentResult(
            agent_name="parallel_task",
            success=False,
            error="PARALLEL_API_KEY not set"
        )

    try:
        # Create task
        response = await client.post(
            "https://api.parallel.ai/v1/task_run",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "input": prompt,
                "processor": "base",
            },
            timeout=30.0,
        )
        response.raise_for_status()
        task_data = response.json()
        run_id = task_data.get("run_id")

        # Poll for result
        for _ in range(60):  # max 60 attempts
            await asyncio.sleep(2)
            result_response = await client.get(
                f"https://api.parallel.ai/v1/task_run/{run_id}",
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=30.0,
            )
            result_response.raise_for_status()
            result_data = result_response.json()

            if result_data.get("status") == "completed":
                return AgentResult(
                    agent_name="parallel_task",
                    success=True,
                    raw_response=result_data,
                    text_response=result_data.get("result", ""),
                )
            elif result_data.get("status") in ("failed", "cancelled"):
                return AgentResult(
                    agent_name="parallel_task",
                    success=False,
                    raw_response=result_data,
                    error=f"Task {result_data.get('status')}",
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


async def call_perplexity_pro(prompt: str, client: httpx.AsyncClient) -> AgentResult:
    """Call Perplexity Pro Search API."""
    api_key = os.getenv("PERPLEXITY_API_KEY")
    if not api_key:
        return AgentResult(
            agent_name="perplexity_pro",
            success=False,
            error="PERPLEXITY_API_KEY not set"
        )

    try:
        response = await client.post(
            "https://api.perplexity.ai/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "sonar-pro",
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=120.0,
        )
        response.raise_for_status()
        data = response.json()
        text = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        return AgentResult(
            agent_name="perplexity_pro",
            success=True,
            raw_response=data,
            text_response=text,
        )
    except Exception as e:
        return AgentResult(
            agent_name="perplexity_pro",
            success=False,
            error=str(e),
        )


async def call_google_adk(prompt: str, client: httpx.AsyncClient) -> AgentResult:
    """Call Google ADK via Gemini API."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return AgentResult(
            agent_name="google_adk",
            success=False,
            error="GOOGLE_API_KEY not set"
        )

    try:
        response = await client.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}",
            headers={"Content-Type": "application/json"},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
            },
            timeout=120.0,
        )
        response.raise_for_status()
        data = response.json()
        text = (
            data.get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [{}])[0]
            .get("text", "")
        )
        return AgentResult(
            agent_name="google_adk",
            success=True,
            raw_response=data,
            text_response=text,
        )
    except Exception as e:
        return AgentResult(
            agent_name="google_adk",
            success=False,
            error=str(e),
        )


async def call_manus_api(prompt: str, client: httpx.AsyncClient) -> AgentResult:
    """Call Manus API."""
    api_key = os.getenv("MANUS_API_KEY")
    if not api_key:
        return AgentResult(
            agent_name="manus_api",
            success=False,
            error="MANUS_API_KEY not set"
        )

    try:
        # Create task
        response = await client.post(
            "https://open.manus.im/api/tasks",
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

        # Poll for result
        for _ in range(120):  # max 120 attempts (4 min)
            await asyncio.sleep(2)
            result_response = await client.get(
                f"https://open.manus.im/api/tasks/{task_id}",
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
    async with httpx.AsyncClient() as client:
        tasks = [
            call_claude_agent(prompt, client),
            call_openai_agent(prompt, client),
            call_parallel_task(prompt, client),
            call_perplexity_pro(prompt, client),
            call_google_adk(prompt, client),
            call_manus_api(prompt, client),
        ]
        return await asyncio.gather(*tasks)


def save_results(results: list[AgentResult], input_file: Path) -> None:
    """Save results to files in the same directory as input."""
    output_dir = input_file.parent
    stem = input_file.stem

    for result in results:
        # Save raw JSON response
        json_path = output_dir / f"{result.agent_name}_{stem}.json"
        json_data = {
            "agent_name": result.agent_name,
            "success": result.success,
            "raw_response": result.raw_response,
            "error": result.error,
        }
        json_path.write_text(json.dumps(json_data, indent=2))

        # Save text response if available
        if result.text_response:
            md_path = output_dir / f"{result.agent_name}_{stem}.md"
            md_path.write_text(result.text_response)

        # Print status
        status = "✓" if result.success else "✗"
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
    # Read input file
    content = input_file.read_text()
    typer.echo(f"Read {len(content)} characters from {input_file}")

    # Run all agents
    typer.echo("\nCalling agents...")
    results = asyncio.run(run_all_agents(content))

    # Save results
    typer.echo("\nSaving results...")
    save_results(results, input_file.resolve())

    typer.echo("\nDone!")


if __name__ == "__main__":
    app()
