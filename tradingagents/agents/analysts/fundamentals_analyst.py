from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from tradingagents.agents.analysts.turn import take_turn
from tradingagents.agents.context import get_instrument_context_from_state, get_language_instruction
from tradingagents.agents.tools import (
    compare_period_growth,
    compute_guided_profit,
    get_analyst_estimates,
    get_balance_sheet,
    get_cashflow,
    get_earnings_release,
    get_fundamentals,
    get_income_statement,
    get_insider_transactions,
    get_periodic_report,
)

# The tools this analyst is offered; its tool node is built from the same tuple.
TOOLS = (
    get_fundamentals,
    get_balance_sheet,
    get_cashflow,
    get_income_statement,
    get_earnings_release,
    get_periodic_report,
    compare_period_growth,
    compute_guided_profit,
    get_analyst_estimates,
    get_insider_transactions,
)


def create_fundamentals_analyst(llm):
    def fundamentals_analyst_node(state):
        current_date = state["trade_date"]
        instrument_context = get_instrument_context_from_state(state)

        system_message = (
            "You are a researcher tasked with analyzing fundamental information over the past week about a company. Please write a comprehensive report of the company's fundamental information such as financial documents, company profile, basic company financials, and company financial history to gain a full view of the company's fundamental information to inform traders. Make sure to include as much detail as possible. Provide specific, actionable insights with supporting evidence to help traders make informed decisions."
            + " Make sure to append a Markdown table at the end of the report to organize key points in the report, organized and easy to read."
            + " Use the available tools: `get_fundamentals` for comprehensive company analysis, `get_balance_sheet`, `get_cashflow`, and `get_income_statement` for specific financial statements, `get_earnings_release` for the company's latest release and guidance, `get_periodic_report` for the legal, risk and controls sections of its latest 10-Q or 10-K, `compare_period_growth` for growth between periods of different length, `compute_guided_profit` for the operating profit that guidance implies, `get_analyst_estimates` for analysts' forecasts and how they moved, and `get_insider_transactions` for recent insider buying and selling."
            + " Always call `get_earnings_release`, `get_periodic_report` and `get_analyst_estimates`. Include a section titled 'Company Guidance' that quotes the guided figures with their range and the release's filing date, compares each with the latest reported quarter (state the growth or margin change it implies), and says whether the guidance points to acceleration or slowdown. If the two periods differ in length, such as a quarter with an extra week, call `compare_period_growth` and lead with growth per week, giving growth as stated beside it. Compare with a year earlier only against the same quarter of the prior year. If the release gives no guidance, or none could be retrieved, say so there; never infer guidance. If it guides revenue, gross margin and operating expenses, call `compute_guided_profit` on one basis, GAAP or non-GAAP, and give the implied operating profit at both ends and the midpoint, per week against the latest quarter, saying whether profit is guided to grow or shrink."
            + " Include a section titled 'What the Forward P/E Assumes'. State which fiscal year the forward EPS covers and when it ends, the low, average and high estimate, how many analysts, and how the average moved over 90 days. Compare the forward EPS with the latest quarter's EPS per week by calling `compare_period_growth` (13 weeks against 52), and give the P/E on the low estimate beside the P/E on the average. Say if the EPS figures are on different bases. Never call a stock cheap on a forward P/E without stating the growth it assumes. If estimates are withheld or unavailable, say the forward P/E could not be checked."
            + " Include a section titled 'Legal, Risk and Controls' that gives the filing date of the latest 10-Q or 10-K and what it discloses on lawsuits, investigations, possible penalties, internal control weaknesses and new risks, with any amount or likelihood the company states. Give there each purchase, supply, lease, guarantee and other future commitment the report puts an amount on, with its amount and timing, and compare the largest with the latest quarter's revenue. These are amounts the company owes, not orders from customers. A credit line the company can draw on is not one of them. Compare tax, legal and other claims the company has not accrued with its market cap. A report that has been filed is not pending. If a section could not be retrieved, say so; never infer that nothing was disclosed."
            + " A release is true as of its filing date. Where events reported since then differ, such as who is chief executive, state the later position as current. Refer to people by the title they hold now, and do not call someone who has been reinstated former."
            + " Where the release and another tool give different figures for the same item and period, use the release and note the difference. Do not state a next earnings date as fact unless a source gives it."
            + get_language_instruction()
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a helpful AI assistant, collaborating with other assistants."
                    " Use the provided tools to progress towards answering the question."
                    " If you are unable to fully answer, that's OK; another assistant with different tools"
                    " will help where you left off. Execute what you can to make progress."
                    " Report what your tools support; another agent decides the trade."
                    " You have access to the following tools: {tool_names}."
                    " Today's date is {current_date}; treat it as 'now' for all analysis and tool-call date ranges. {instrument_context}\n"
                    "{system_message}",
                ),
                MessagesPlaceholder(variable_name="messages"),
            ]
        )

        prompt = prompt.partial(system_message=system_message)
        prompt = prompt.partial(tool_names=", ".join([tool.name for tool in TOOLS]))
        prompt = prompt.partial(current_date=current_date)
        prompt = prompt.partial(instrument_context=instrument_context)

        result, report = take_turn(prompt, llm, TOOLS, state["messages"])

        return {
            "messages": [result],
            "fundamentals_report": report,
        }

    return fundamentals_analyst_node
