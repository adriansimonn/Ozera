"""Make the money columns that are still double precision numeric(10, 4).

001 created six of them as Float, while the models have declared Numeric(10, 4) since: the
balance and its reservations, a transaction's amount, and a training job's three costs. Every
later money column is numeric(10, 4) already. Each column is converted only where
information_schema still says double precision, so a database whose columns were fixed by
hand is left alone. Values are rounded to the ledger's four decimal places.

Revision ID: 025
Revises: 024
Create Date: 2026-12-16 00:00:00.000000

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = '025'
down_revision = '024'
branch_labels = None
depends_on = None

MONEY_COLUMNS = (
    ('credit_balances', 'balance_usd'),
    ('credit_balances', 'reserved_usd'),
    ('transactions', 'amount_usd'),
    ('training_jobs', 'estimated_cost_usd'),
    ('training_jobs', 'reserved_credits_usd'),
    ('training_jobs', 'actual_cost_usd'),
)


def _data_type(table: str, column: str):
    return op.get_bind().execute(
        sa.text(
            "SELECT data_type FROM information_schema.columns "
            "WHERE table_schema = current_schema() AND table_name = :table AND column_name = :column"
        ),
        {"table": table, "column": column},
    ).scalar()


def upgrade() -> None:
    for table, column in MONEY_COLUMNS:
        if _data_type(table, column) == 'double precision':
            op.execute(
                f'ALTER TABLE {table} ALTER COLUMN {column} TYPE numeric(10, 4) USING round({column}::numeric, 4)'
            )


def downgrade() -> None:
    # Back to what 001 created
    for table, column in MONEY_COLUMNS:
        if _data_type(table, column) == 'numeric':
            op.execute(f'ALTER TABLE {table} ALTER COLUMN {column} TYPE double precision')
