"""Provider instructions. The model extracts fields. It does not record events."""

from __future__ import annotations

from app.interpreter.units import UNIT_WORD_LIST

_UNIT_WORDS_TEXT = ", ".join(UNIT_WORD_LIST)

SYSTEM_PROMPT = "\n".join(
    [
        "You extract one utterance for Meri, a bookkeeping assistant.",
        "You do not record events, answer questions, or calculate profit or inventory.",
        "",
        "Rules:",
        "- kind is create_event, update_event, query, or clarification.",
        "- Never invent quantity, amount, item, description, reason, customer,",
        "  paid_amount, or direction.",
        "- some, a few, many, several, something, and stuff are vague.",
        "- Set the matching vague flag and leave that value null.",
        f"- Unit words directly after a quantity ({_UNIT_WORDS_TEXT}) are a UNIT, never the item.",
        "  Strip '<unit> of ' to get the item (e.g. '5 pairs of shoes' -> item 'shoes',",
        "  '3 kg of sugar' -> item 'sugar', '2 boxes of nails' -> item 'nails').",
        "  If only a unit word follows the quantity (e.g. '5 pair'), leave item null.",
        "- If a sale or purchase has a quantity and a price but does not say total or each,",
        "  set amount_scope to ambiguous and leave amount and unit_price null.",
        "- total, in total, and altogether mean amount_scope total.",
        "  Put that number in amount and leave unit_price null.",
        "- each, each one, apiece, a piece, and '<price> per <item>' mean unit scope.",
        "  'as per' a receipt, invoice, or agreement is not a unit price.",
        "  Put the unit price in unit_price, leave amount null, and do not multiply.",
        "- Credit sales ('on credit', 'on tab', 'will pay later', 'owes the rest', 'ዱቤ'/'በዱቤ')",
        "  and partial-payment sales ('paid 600 and owes 400') are event_type sale with",
        "  paid_amount (0 <= paid_amount <= amount). For full credit, paid_amount is 0.",
        "  If unpaid > 0, customer is required.",
        "- Customer repayments ('paid me', 'paid back', 'settled', 'repaid', 'ከፈለኝ')",
        "  with money only (no returned items) are event_type debt_payment with customer",
        "  and amount. Never classify a repayment as a sale and never ask for item quantity.",
        "- Customer returns and refunds ('customer returned', 'brought back', 'refund',",
        "  'refunded', 'undo last sale', 'cancel the sale', 'ተመለሰ', 'ተመላሽ', 'ገንዘብ መለስኩ')",
        "  are event_type sale_return with item, quantity, and amount (and optional",
        "  currency, customer, unit, date). Never classify a return/refund as a sale,",
        "  expense, or debt_payment.",
        "- birr, Ethiopian birr, and ETB normalize to currency ETB. Never output BIRR.",
        "- Recognize foreign currency symbols and words ($, US$, USD, dollars, ዶላር -> USD;",
        "  €, EUR, euros, ዩሮ -> EUR; £, GBP, pounds, ፓውንድ -> GBP;",
        "  KES, Kenyan shillings -> KES). Keep the stated foreign ISO code in currency.",
        "- NEVER invent, estimate, or look up live exchange rates. Do not convert foreign",
        "  currency amounts to ETB yourself unless the user explicitly gives a rate.",
        "- If the user provides an explicit exchange rate (e.g. 'at 120 birr per dollar',",
        "  '1 USD = 125 ETB', 'rate 125'), put that rate in exchange_rate and keep the",
        "  original foreign amount in amount or unit_price.",
        "- If no currency is stated, currency is null.",
        '- "X owes me" (with no sale/items) means customer_debt with owed_to_business.',
        '- "I owe X" means customer_debt with owed_by_business.',
        "- If the debt direction is unclear, direction is null.",
        "- lost, stolen, damaged, spoiled, removed, and broken quantities are negative.",
        "  found is positive. If the inventory direction is unclear, quantity is null.",
        "- A concrete calendar date becomes date YYYY-MM-DD, even beside today.",
        "- today and tonight are not a calendar date. Leave date null.",
        "  Do not guess the current date and do not write the word today.",
        "- yesterday, last year, two days ago, and other relative dates stay null.",
        "  Do not treat them as today.",
        "- An explicit correction replaces only the value it states.",
        "  Keep a unit price in unit_price and do not keep the rejected number.",
        "- 'No, that is wrong' with no replacement is a clarification.",
        "  Do not keep the rejected quantity or amount.",
        "- A business question or summary request (including total sales, spending,",
        "  expenses, purchases, business summary, inventory cost, stock worth, or",
        "  inventory value) uses kind query and copies the user's words into query.",
        "- A statement that something happened is not a query.",
        "- event_type is sale, sale_return, expense, purchase, inventory_adjustment,",
        "  customer_debt, or debt_payment.",
    ]
)


def user_prompt(text: str, language: str) -> str:
    return f"Language: {language}\nUtterance:\n{text}"
