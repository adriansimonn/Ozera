"""Circuit graphs become stored runs.

A completed job's graph moves from the SAE volume into the run store (services/circuit_graphs.py),
as the run whose ID is the job's. Two flags on the job say how:

- predates_runs: the job was completed when this migration ran. Its graph is registered as a
  saved run, counted against its user's storage limit even past it, so nothing an account
  already had starts to expire. A graph built afterwards is kept 30 days unless saved, like
  every run.
- graph_moved: the graph is no longer on the volume (it is a run, or there was none to move).
  The backend's reconciler moves every completed job's graph that isn't.

The downgrade drops the flags. Graphs already moved stay in the store: the earlier backend
reads graphs from the volume, where they no longer are.

Revision ID: 030
Revises: 029
Create Date: 2026-12-17 00:00:00.000000

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = '030'
down_revision = '029'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column('circuit_jobs', sa.Column('predates_runs', sa.Boolean(), server_default=sa.false(), nullable=False))
    op.add_column('circuit_jobs', sa.Column('graph_moved', sa.Boolean(), server_default=sa.false(), nullable=False))
    op.execute("UPDATE circuit_jobs SET predates_runs = true WHERE status = 'completed'")


def downgrade() -> None:
    op.drop_column('circuit_jobs', 'graph_moved')
    op.drop_column('circuit_jobs', 'predates_runs')
