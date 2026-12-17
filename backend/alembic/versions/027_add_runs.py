"""Add stored runs (STORAGE_PLAN.md, Phase 1): runs, run_blobs, run_input_refs, storage_usage,
and users.last_seen_at and storage_bonus_bytes.

runs: one row per charged computation kept for its user, with its inputs, model versions and
result (inline when small, else as objects in the blob store). run_blobs: an uploaded input,
stored once per user and content; run_input_refs: which runs use it. storage_usage: one row per
user, seeded here with the limit the user's purchases give (50 MB per purchased dollar, at
least 100 MB, at most 50 GB; services/runs/usage.py keeps it from then on).

runs has no ON DELETE CASCADE from users: a run owns objects outside the database, so its rows
are removed only by services/runs/store.py, after its objects.

Revision ID: 027
Revises: 026
Create Date: 2026-12-16 00:00:00.000000

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision = '027'
down_revision = '026'
branch_labels = None
depends_on = None

# The limit as of this migration (SAVED_BYTES_PER_USD, FREE_ACCOUNT_BYTES and SAVED_BYTES_MAX in
# services/credit_service.py); literal, so a later change there doesn't change what this seeded
BYTES_PER_USD = 50_000_000
FREE_BYTES = 100_000_000
MAX_BYTES = 50_000_000_000

OWNER = "user_id IN (SELECT id FROM public.users WHERE supabase_user_id = auth.uid()::text)"


def upgrade() -> None:
    op.add_column('users', sa.Column('last_seen_at', sa.DateTime(), nullable=True))
    op.add_column('users', sa.Column('storage_bonus_bytes', sa.BigInteger(), server_default='0', nullable=False))

    op.create_table(
        'runs',
        sa.Column('id', sa.String(36), primary_key=True),
        sa.Column('user_id', sa.Integer(), sa.ForeignKey('users.id'), nullable=False),
        sa.Column('public_id', sa.String(64), nullable=False),
        sa.Column('kind', sa.String(40), nullable=False),
        sa.Column('view', sa.String(40), nullable=True),
        sa.Column('status', sa.String(20), server_default='stored', nullable=False),
        sa.Column('parent_id', sa.String(36), sa.ForeignKey('runs.id'), nullable=True),
        sa.Column('root_id', sa.String(36), nullable=False),
        sa.Column('title', sa.String(200), nullable=True),
        sa.Column('pinned', sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column('model', sa.String(255), nullable=True),
        sa.Column('models', postgresql.JSONB(), nullable=True),
        sa.Column('inputs', postgresql.JSONB(), nullable=True),
        sa.Column('summary', postgresql.JSONB(), nullable=True),
        sa.Column('result', sa.LargeBinary(), nullable=True),
        sa.Column('parts', postgresql.JSONB(), nullable=True),
        sa.Column('store', sa.String(20), nullable=True),
        sa.Column('format', sa.Integer(), server_default='1', nullable=False),
        sa.Column('bytes', sa.BigInteger(), server_default='0', nullable=False),
        sa.Column('cost_usd', sa.Numeric(precision=10, scale=4), nullable=True),
        sa.Column('hold_usd', sa.Numeric(precision=10, scale=4), nullable=True),
        sa.Column('created_at', sa.DateTime(), server_default=sa.func.now(), nullable=False),
        sa.Column('finalized_at', sa.DateTime(), nullable=True),
        sa.Column('last_opened_at', sa.DateTime(), nullable=True),
        sa.Column('expires_at', sa.DateTime(), nullable=True),
        sa.Column('attention_expires_at', sa.DateTime(), nullable=True),
        sa.UniqueConstraint('user_id', 'public_id', name='uq_runs_user_public_id'),
    )
    op.create_index('ix_runs_user_created', 'runs', ['user_id', 'created_at'])
    op.create_index('ix_runs_status_expires', 'runs', ['status', 'expires_at'])
    op.create_index('ix_runs_root_id', 'runs', ['root_id'])

    op.create_table(
        'run_blobs',
        sa.Column('id', sa.Integer(), primary_key=True),
        sa.Column('user_id', sa.Integer(), sa.ForeignKey('users.id'), nullable=False, index=True),
        sa.Column('sha256', sa.String(64), nullable=False),
        sa.Column('bytes', sa.BigInteger(), nullable=False),
        sa.Column('key', sa.String(300), nullable=False),
        sa.Column('created_at', sa.DateTime(), server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint('user_id', 'sha256', name='uq_run_blobs_user_sha256'),
    )

    op.create_table(
        'run_input_refs',
        sa.Column('run_id', sa.String(36), sa.ForeignKey('runs.id', ondelete='CASCADE'), primary_key=True),
        sa.Column('blob_id', sa.Integer(), sa.ForeignKey('run_blobs.id'), primary_key=True, index=True),
    )

    op.create_table(
        'storage_usage',
        sa.Column('user_id', sa.Integer(), sa.ForeignKey('users.id'), primary_key=True),
        sa.Column('counted_bytes', sa.BigInteger(), server_default='0', nullable=False),
        sa.Column('recent_bytes', sa.BigInteger(), server_default='0', nullable=False),
        sa.Column('saved_items', sa.Integer(), server_default='0', nullable=False),
        sa.Column('limit_bytes', sa.BigInteger(), server_default='0', nullable=False),
        sa.Column('chat_bytes', sa.BigInteger(), server_default='0', nullable=False),
        sa.Column('probe_bytes', sa.BigInteger(), server_default='0', nullable=False),
        sa.Column('model_bytes', sa.BigInteger(), server_default='0', nullable=False),
        sa.Column('sae_bytes', sa.BigInteger(), server_default='0', nullable=False),
        sa.Column('dataset_bytes', sa.BigInteger(), server_default='0', nullable=False),
        sa.Column('egress_bytes', sa.BigInteger(), server_default='0', nullable=False),
        sa.Column('egress_period', sa.Date(), nullable=True),
    )

    # Every user's limit, from the credits they have bought (granted credits add no storage)
    op.execute(f"""
        INSERT INTO storage_usage (user_id, limit_bytes)
        SELECT u.id,
               LEAST({MAX_BYTES}, GREATEST({FREE_BYTES}, FLOOR({BYTES_PER_USD} * COALESCE(SUM(t.amount_usd), 0))))::bigint
                   + u.storage_bonus_bytes
        FROM users u
        LEFT JOIN transactions t ON t.user_id = u.id AND t.transaction_type = 'CREDIT_PURCHASE'
        GROUP BY u.id
    """)

    # Row level security, like every other table: the backend (the table owner) serves these;
    # the policies only let a signed-in user read their own rows
    for table in ('runs', 'run_blobs', 'run_input_refs', 'storage_usage'):
        op.execute(f'ALTER TABLE public.{table} ENABLE ROW LEVEL SECURITY')
    op.execute(f'CREATE POLICY "Users can read own runs" ON public.runs FOR SELECT TO authenticated USING ({OWNER})')
    op.execute(f'CREATE POLICY "Users can read own run blobs" ON public.run_blobs FOR SELECT TO authenticated USING ({OWNER})')
    op.execute(f'CREATE POLICY "Users can read own storage usage" ON public.storage_usage FOR SELECT TO authenticated USING ({OWNER})')
    op.execute("""
        CREATE POLICY "Users can read own run input refs"
        ON public.run_input_refs
        FOR SELECT
        TO authenticated
        USING (run_id IN (
            SELECT r.id FROM public.runs r
            JOIN public.users u ON u.id = r.user_id
            WHERE u.supabase_user_id = auth.uid()::text
        ))
    """)


def downgrade() -> None:
    # The rows go; objects already written to the blob store stay there (delete the u/ prefix by hand)
    op.execute('DROP POLICY IF EXISTS "Users can read own run input refs" ON public.run_input_refs')
    op.execute('DROP POLICY IF EXISTS "Users can read own storage usage" ON public.storage_usage')
    op.execute('DROP POLICY IF EXISTS "Users can read own run blobs" ON public.run_blobs')
    op.execute('DROP POLICY IF EXISTS "Users can read own runs" ON public.runs')
    op.drop_table('storage_usage')
    op.drop_table('run_input_refs')
    op.drop_table('run_blobs')
    op.drop_index('ix_runs_root_id', table_name='runs')
    op.drop_index('ix_runs_status_expires', table_name='runs')
    op.drop_index('ix_runs_user_created', table_name='runs')
    op.drop_table('runs')
    op.drop_column('users', 'storage_bonus_bytes')
    op.drop_column('users', 'last_seen_at')
