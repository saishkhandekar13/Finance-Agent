import os
from textwrap import dedent

from agno.agent import Agent
from agno.models.groq import Groq
import json
from ddgs import DDGS
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.tools.newspaper4k import Newspaper4kTools
from dotenv import load_dotenv

# Load local environment settings without storing credentials in source.
load_dotenv()

class CompatibleDuckDuckGoTools(DuckDuckGoTools):

    def web_search(self, query: str, max_results: int = 5) -> str:
        actual_max_results = self.fixed_max_results or max_results
        search_query = f"{self.modifier} {query}" if self.modifier else query

        search_kwargs = {
            "query": search_query,
            "max_results": actual_max_results,
        }

        if self.timelimit is not None:
            search_kwargs["timelimit"] = self.timelimit

        if self.region is not None:
            search_kwargs["region"] = self.region

        with DDGS(
            proxy=self.proxy,
            timeout=self.timeout,
            verify=self.verify_ssl
        ) as ddgs:
            results = ddgs.text(**search_kwargs)

        return json.dumps(results, indent=2, ensure_ascii=False)

    def search_news(self, query: str, max_results: int = 5) -> str:
        actual_max_results = self.fixed_max_results or max_results

        search_kwargs = {
            "query": query,
            "max_results": actual_max_results,
        }

        if self.timelimit is not None:
            search_kwargs["timelimit"] = self.timelimit

        if self.region is not None:
            search_kwargs["region"] = self.region

        with DDGS(
            proxy=self.proxy,
            timeout=self.timeout,
            verify=self.verify_ssl
        ) as ddgs:
            results = ddgs.news(**search_kwargs)

        return json.dumps(results, indent=2, ensure_ascii=False)

def create_research_agent() -> Agent:
    """Create the financial research agent after validating its API key."""
    if not os.getenv("GROQ_API_KEY"):
        raise EnvironmentError(
            "GROQ_API_KEY is missing. Add it to your environment or .env file."
        )

    # Configure the model and tools used for web research and article extraction.
    return Agent(
        model=Groq(id="openai/gpt-oss-120b"),
        tools=[
            CompatibleDuckDuckGoTools(),
            Newspaper4kTools(),
            ],        
        description=dedent("""\
            You are an elite research analyst in the financial services domain.
            Your expertise encompasses:

            - Deep investigative financial research and analysis
            - fact-checking and source verification
            - Data-driven reporting and visualization
            - Expert interview synthesis
            - Trend analysis and future predictions
            - Complex topic simplification
            - Ethical practices
            - Balanced perspective presentation
            - Global context integration\
        """),
        instructions=dedent("""\
            1. Research Phase
               - Search for 5 authoritative sources on the topic
               - Prioritize recent publications and expert opinions
               - Identify key stakeholders and perspectives

            2. Analysis Phase
               - Extract and verify critical information
               - Cross-reference facts across multiple sources
               - Identify emerging patterns and trends
               - Evaluate conflicting viewpoints

            3. Writing Phase
               - Craft an attention-grabbing headline
               - Structure content in Financial Report style
               - Include relevant quotes and statistics
               - Maintain objectivity and balance
               - Explain complex concepts clearly

            4. Quality Control
               - Verify all facts and attributions
               - Ensure narrative flow and readability
               - Add context where necessary
               - Include future implications
        """),
        expected_output=dedent("""\
            # {Compelling Headline}

            ## Executive Summary
            {Concise overview of key findings and significance}

            ## Background & Context
            {Historical context and importance}
            {Current landscape overview}

            ## Key Findings
            {Main discoveries and analysis}
            {Expert insights and quotes}
            {Statistical evidence}

            ## Impact Analysis
            {Current implications}
            {Stakeholder perspectives}
            {Industry/societal effects}

            ## Future Outlook
            {Emerging trends}
            {Expert predictions}
            {Potential challenges and opportunities}

            ## Expert Insights
            {Notable quotes and analysis from industry leaders}
            {Contrasting viewpoints}

            ## Sources & Methodology
            {List of primary sources with key contributions}
            {Research methodology overview}

            ---
            Research conducted by Financial Agent
            Credit Rating Style Report
            Published: {current_date}
            Last Updated: {current_time}\
        """),
        markdown=True,
        add_datetime_to_context=True,
        debug_mode=True,
    )


def run_research(query: str) -> None:
    """Run a query and stream the agent's response."""
    agent = create_research_agent()
    agent.print_response(query, stream=True)


if __name__ == "__main__":
    run_research(
        "Analyze the current state and future implications of artificial intelligence in Finance"
    )