"""Named inputs: a name, a kind and a description on run_blobs.

An input a run used (uploaded rows, pairs, texts, a concept of the user's own) is already kept
once per user and content in run_blobs. A user can now save one under a name and pick it again
(services/runs/inputs.py): name is what they call it, kind which picker offers it (dataset,
pairs, texts, concept), meta what a list shows of it without reading it (counts, label names),
named_at when it was saved. A named row outlives the runs that used it and counts against its
user's storage limit; a row with no name is what it was before.

A user's names are unique within a kind, whatever their case, so a name picks one input.

Run it before the backend that reads the columns. The backend before it works on the migrated
schema: the columns are nullable and it never names a row.

The downgrade drops the names. An input that only its name kept is then removed with its
user's next expired or deleted run, and the daily recount takes the names' bytes off.

Revision ID: 032
Revises: 031
Create Date: 2026-12-19 00:00:00.000000

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision = '032'
down_revision = '031'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column('run_blobs', sa.Column('name', sa.String(100), nullable=True))
    op.add_column('run_blobs', sa.Column('kind', sa.String(20), nullable=True))
    op.add_column('run_blobs', sa.Column('meta', postgresql.JSONB(), nullable=True))
    op.add_column('run_blobs', sa.Column('named_at', sa.DateTime(), nullable=True))
    op.create_index(
        'uq_run_blobs_user_kind_name', 'run_blobs', ['user_id', 'kind', sa.text('lower(name)')],
        unique=True, postgresql_where=sa.text('name IS NOT NULL'),
    )


def downgrade() -> None:
    op.drop_index('uq_run_blobs_user_kind_name', table_name='run_blobs')
    op.drop_column('run_blobs', 'named_at')
    op.drop_column('run_blobs', 'meta')
    op.drop_column('run_blobs', 'kind')
    op.drop_column('run_blobs', 'name')
