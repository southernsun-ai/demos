# invoice-extraction-pydantic-ai

Turn a folder of invoice PDFs into a spreadsheet, and catch the ones the AI reads wrong. One file.

Code for the guide **[Extract Invoice Data from PDFs with Pydantic AI](https://www.southernsun.dev/guides/pydantic-ai-extract-invoice-data)**.

## Run it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and an API key from the [Claude Platform](https://platform.claude.com). uv installs Python and the pinned packages listed at the top of `extract.py` for you.

```bash
git clone https://github.com/southernsun-ai/demos.git
cd demos/invoice-extraction-pydantic-ai
export ANTHROPIC_API_KEY=your-key
uv run extract.py
```

It reads the sample in `invoices/` (a produce invoice with a credit line; the vendor is made up). After Pydantic AI's startup banner you'll see:

```text
OK invoice-88412.pdf 140.30
Saved invoices-2026-12-03.csv
```

The CSV has one row per line item, plus a `Tax` row when there's tax, so the amount column adds up to the invoice total. Put your own PDFs in `invoices/` and run it again.

## How it works

1. [LiteParse](https://github.com/run-llama/liteparse) turns each PDF into text on your machine. Free, with OCR for scans.
2. [Pydantic AI](https://pydantic.dev/docs/ai/overview/) has the model fill in the `Invoice` class.
3. `check_the_math` adds up the lines. If they don't match the total, Pydantic AI sends the error back and the model reads it again. If the second read is still wrong, you see `CHECK BY HAND` and nothing is saved for that file.

A PDF that can't be read, or an API error like a rate limit, prints `SKIPPED` with the reason, and the run carries on.

## Good to know

- It only catches mistakes that break the math. A misread date, invoice number or vendor still adds up, so spot-check a few rows.
- Each run writes a new dated CSV from everything in `invoices/`. Move PDFs out once they're done, or you pay to read them again.
- Other models: change the model string and add that provider's extra to the dependencies at the top of `extract.py`, for example `pydantic-ai-slim[openai]`. For one key across providers, use the [Pydantic AI Gateway](https://pydantic.dev/docs/ai/overview/gateway/) with `'gateway/anthropic:claude-sonnet-5-5'` and `PYDANTIC_AI_GATEWAY_API_KEY`.
- `extract.py.lock` pins every package version uv installs. Tested 2026-12-03 with [pydantic-ai-slim](https://pypi.org/project/pydantic-ai-slim/) 2.78.0 and [LiteParse](https://pypi.org/project/liteparse/) 2.21.5.

`sample/invoice-88412.html` is the source of the sample PDF.

## About

Built by Gabriel Alexander through [Southern Sun](https://www.southernsun.dev). MIT licensed.
