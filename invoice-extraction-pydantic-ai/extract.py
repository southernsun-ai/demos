# /// script
# requires-python = ">=3.12"
# dependencies = ["pydantic-ai-slim[anthropic]==2.78.0", "liteparse==2.21.5"]
# ///
import csv
from datetime import date
from decimal import Decimal
from pathlib import Path

from liteparse import LiteParse
from pydantic import BaseModel, Field, model_validator
from pydantic_ai import Agent, UnexpectedModelBehavior


class LineItem(BaseModel):
    description: str
    amount: Decimal


class Invoice(BaseModel):
    vendor: str
    invoice_number: str
    invoice_date: date
    line_items: list[LineItem] = Field(min_length=1)
    tax: Decimal
    total: Decimal

    @model_validator(mode='after')
    def check_the_math(self):
        lines = sum(item.amount for item in self.line_items)
        if lines + self.tax != self.total:
            raise ValueError(
                f'Lines {lines} plus tax {self.tax} is not the total '
                f'{self.total}. Read the invoice again for a missed line.'
            )
        return self


agent = Agent(
    'anthropic:claude-sonnet-5-5',
    output_type=Invoice,
    instructions=(
        'Copy the invoice exactly as printed. Shipping, fees, discounts and '
        'credits are line items, and discounts and credits are negative. '
        'Tax is 0 if there is none. Never change or invent a number.'
    ),
)
parser = LiteParse(quiet=True)

pdfs = sorted(Path('invoices').glob('*.pdf', case_sensitive=False))
if not pdfs:
    raise SystemExit('No PDFs found in the invoices folder.')

csv_file = f'invoices-{date.today()}.csv'
with open(csv_file, 'w', newline='') as f:
    rows = csv.writer(f)
    rows.writerow(['file', 'vendor', 'invoice', 'date', 'item', 'amount'])

    for pdf in pdfs:
        try:
            text = parser.parse(pdf).text
            invoice = agent.run_sync(text).output
        except UnexpectedModelBehavior:
            print('CHECK BY HAND', pdf.name)
            continue
        except Exception as error:
            print('SKIPPED', pdf.name, error)
            continue

        items = [(item.description, item.amount) for item in invoice.line_items]
        if invoice.tax:
            items.append(('Tax', invoice.tax))
        for description, amount in items:
            rows.writerow([pdf.name, invoice.vendor, invoice.invoice_number,
                           invoice.invoice_date, description, f'{amount:.2f}'])
        print('OK', pdf.name, f'{invoice.total:.2f}')

print('Saved', csv_file)
