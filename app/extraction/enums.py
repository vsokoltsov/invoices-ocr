from enum import StrEnum

IGNORE_INDEX = -100


class InvoiceField(StrEnum):
    INVOICE_CLIENT_ADDRESS = "invoice.client_address"
    INVOICE_CLIENT_NAME = "invoice.client_name"
    INVOICE_SELLER_ADDRESS = "invoice.seller_address"
    INVOICE_SELLER_NAME = "invoice.seller_name"
    INVOICE_NUMBER = "invoice.invoice_number"
    INVOICE_DATE = "invoice.invoice_date"
    ACCOUNT_NUMBER = "payment_instructions.account_number"
    SUBTOTAL_TAX = "subtotal.tax"
    SUBTOTAL_TOTAL = "subtotal.total"
    AMOUNT_DUE = "other_fields.amount_due"


class InvoiceBIOLabel(StrEnum):
    CLIENT_ADDRESS = "CLIENT_ADDRESS"
    CLIENT_NAME = "CLIENT_NAME"
    SELLER_ADDRESS = "SELLER_ADDRESS"
    SELLER_NAME = "SELLER_NAME"
    INVOICE_NUMBER = "INVOICE_NUMBER"
    INVOICE_DATE = "INVOICE_DATE"
    ACCOUNT_NUMBER = "ACCOUNT_NUMBER"
    TAX = "TAX"
    TOTAL = "TOTAL"
    AMOUNT_DUE = "AMOUNT_DUE"


FIELD_TO_ENTITY: dict[str, str] = {
    InvoiceField.INVOICE_CLIENT_ADDRESS.value: InvoiceBIOLabel.CLIENT_ADDRESS.value,
    InvoiceField.INVOICE_CLIENT_NAME.value: InvoiceBIOLabel.CLIENT_NAME.value,
    InvoiceField.INVOICE_SELLER_ADDRESS.value: InvoiceBIOLabel.SELLER_ADDRESS.value,
    InvoiceField.INVOICE_SELLER_NAME.value: InvoiceBIOLabel.SELLER_NAME.value,
    InvoiceField.INVOICE_NUMBER.value: InvoiceBIOLabel.INVOICE_NUMBER.value,
    InvoiceField.INVOICE_DATE.value: InvoiceBIOLabel.INVOICE_DATE.value,
    InvoiceField.ACCOUNT_NUMBER.value: InvoiceBIOLabel.ACCOUNT_NUMBER.value,
    InvoiceField.SUBTOTAL_TAX.value: InvoiceBIOLabel.TAX.value,
    InvoiceField.SUBTOTAL_TOTAL.value: InvoiceBIOLabel.TOTAL.value,
}


ITEM_FIELD_TO_ENTITY: dict[str, str] = {
    "items.description": "ITEM_DESCRIPTION",
    "items.quantity": "ITEM_QUANTITY",
    "items.unit_price": "ITEM_UNIT_PRICE_GROSS",
    "items.total_price": "ITEM_AMOUNT_GROSS",
}

AUXILIARY_ITEM_NET_FIELDS: dict[str, str] = {
    "items.unit_price_net": "ITEM_UNIT_PRICE_NET",
    "items.amount_net": "ITEM_AMOUNT_NET",
}

AUXILIARY_ITEM_TAX_FIELDS: dict[str, str] = {
    "items.tax": "ITEM_TAX",
    "items.tax_rate": "ITEM_TAX_RATE",
    "line_item_headers.tax": "ITEM_HEADER_TAX",
    "line_item_headers.tax_rate": "ITEM_HEADER_TAX_RATE",
}

LEGACY_AUXILIARY_ITEM_TEXT_FIELDS: dict[str, str] = {
    "items.code": "ITEM_CODE",
    "items.units_of_measure": "ITEM_UOM",
}

AUXILIARY_ITEM_DISTRACTOR_FIELDS: dict[str, str] = {
    "line_item_headers.code": "ITEM_HEADER_CODE",
    "line_item_headers.units_of_measure": "ITEM_HEADER_UOM",
    **AUXILIARY_ITEM_TAX_FIELDS,
}

AUXILIARY_TABLE_BOUNDARY_FIELDS: dict[str, str] = {
    "line_item_headers.description": "ITEM_HEADER_DESCRIPTION",
    "line_item_headers.quantity": "ITEM_HEADER_QUANTITY",
    "line_item_headers.unit_price": "ITEM_HEADER_UNIT_PRICE_GROSS",
    "line_item_headers.total_price": "ITEM_HEADER_AMOUNT_GROSS",
    "line_item_headers.unit_price_net": "ITEM_HEADER_UNIT_PRICE_NET",
    "line_item_headers.amount_net": "ITEM_HEADER_AMOUNT_NET",
    "subtotal.total": "TABLE_FOOTER_TOTAL",
    "other_fields.amount_total_net": "TABLE_FOOTER_NET",
    "subtotal.tax": "TABLE_FOOTER_TAX",
}
