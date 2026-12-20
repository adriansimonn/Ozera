"""Drop the datasets table.

Nothing has written a row to it since uploaded datasets moved to the datasets volume, where
each one's metadata.json is its record. The last reader (the assistant's check for an uploaded
dataset) now reads the volume. Run this after the backend that no longer has the model: the
one before it still maps the table.

The downgrade makes the table again as 001 and 009 made it (its indexes, row-level security
and the owner's read policy), empty: the rows aren't kept.

Revision ID: 033
Revises: 032
Create Date: 2026-12-18 00:00:00.000000

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = '033'
down_revision = '032'
branch_labels = None
depends_on = None


def upgrade() -> None:
    rows = op.get_bind().execute(sa.text("SELECT count(*) FROM datasets")).scalar()
    print(f"033: dropping datasets ({rows} rows)")
    # Its policy and indexes go with it
    op.drop_table('datasets')


def downgrade() -> None:
    op.create_table(
        'datasets',
        sa.Column('dataset_id', sa.String(length=100), nullable=False),
        sa.Column('user_id', sa.Integer(), nullable=False),
        sa.Column('name', sa.String(length=255), nullable=False),
        sa.Column('file_size_bytes', sa.Integer(), nullable=False),
        sa.Column('num_tokens', sa.Integer(), nullable=False),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ),
        sa.PrimaryKeyConstraint('dataset_id')
    )
    op.create_index(op.f('ix_datasets_created_at'), 'datasets', ['created_at'], unique=False)
    op.create_index(op.f('ix_datasets_user_id'), 'datasets', ['user_id'], unique=False)
    op.execute('ALTER TABLE public.datasets ENABLE ROW LEVEL SECURITY')
    op.execute("""
        CREATE POLICY "Users can read own datasets"
        ON public.datasets
        FOR SELECT
        TO authenticated
        USING (user_id IN (
            SELECT id FROM public.users WHERE supabase_user_id = auth.uid()::text
        ))
    """)
