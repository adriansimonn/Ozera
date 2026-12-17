"""Add maintenance_tasks, and what recovers an assistant turn whose process died.

maintenance_tasks: one row per periodic task (services/maintenance.py). A replica runs a task
only after a conditional update makes it the holder until lease_until.

assistant_chats: open_hold_usd (the hold of the call a running turn has in flight, which a dead
turn is owed back), heartbeat_at (written by the running turn; a turn whose heartbeat stopped
died with its process) and stop_requested_at (the user's Stop, read by the turn wherever it runs).

Revision ID: 026
Revises: 025
Create Date: 2026-12-16 00:00:00.000000

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision = '026'
down_revision = '025'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        'maintenance_tasks',
        sa.Column('name', sa.String(50), primary_key=True),
        sa.Column('holder', sa.String(100), nullable=True),
        sa.Column('lease_until', sa.DateTime(), nullable=True),
        sa.Column('last_ok_at', sa.DateTime(), nullable=True),
        sa.Column('cursor', postgresql.JSONB(), nullable=True),
    )
    # Row level security with no policy, like alembic_version (009): only the backend reads it
    op.execute('ALTER TABLE public.maintenance_tasks ENABLE ROW LEVEL SECURITY')

    op.add_column('assistant_chats', sa.Column('open_hold_usd', sa.Numeric(precision=10, scale=4), server_default='0', nullable=False))
    op.add_column('assistant_chats', sa.Column('heartbeat_at', sa.DateTime(), nullable=True))
    op.add_column('assistant_chats', sa.Column('stop_requested_at', sa.DateTime(), nullable=True))


def downgrade() -> None:
    op.drop_column('assistant_chats', 'stop_requested_at')
    op.drop_column('assistant_chats', 'heartbeat_at')
    op.drop_column('assistant_chats', 'open_hold_usd')
    op.drop_table('maintenance_tasks')
