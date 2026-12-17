"""Add the STORAGE_CHARGE and STORAGE_REFUND transaction types.

Storing has no fee. The one charge is on an upload that crosses the backend (a custom model's
file: the backend pays to send it on to the volume), recorded as STORAGE_CHARGE; STORAGE_REFUND
gives one back.

Revision ID: 028
Revises: 027
Create Date: 2026-12-16 00:00:00.000000

"""
from alembic import op


# revision identifiers, used by Alembic.
revision = '028'
down_revision = '027'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TYPE transactiontype ADD VALUE IF NOT EXISTS 'STORAGE_CHARGE'")
    op.execute("ALTER TYPE transactiontype ADD VALUE IF NOT EXISTS 'STORAGE_REFUND'")


def downgrade() -> None:
    # PostgreSQL can't drop an enum value; like 002-006, 014-020 and 024, the two types stay
    pass
