"""Account deletion: when it was asked for and when it was finished, and shared rows that outlive their author.

users.deletion_requested_at is set the moment a user deletes their account (services/account.py):
from then on the row is a tombstone that no request signs in to. users.deleted_at is set by the
sweeper once the login, the stored objects, the volume folders and the private rows are all gone.

generation_tests, atlas_jobs and autointerp_jobs hold results every user of a shared SAE reads
(a test of a shared explanation, an atlas, a job's explanations). Their user_id becomes nullable
with ON DELETE SET NULL, as feature_explanations and community_names already are, so those rows
stay with no author when the account that paid for them is deleted.

Run it before the backend that reads the two columns. The backend before it works on the
migrated schema: the columns are nullable and nothing it writes leaves user_id empty.

The downgrade drops the two columns (a tombstone is then an inactive row like any other) and
refuses while a row of the three tables has no author: user_id can't be made NOT NULL again
without deleting it.

Revision ID: 031
Revises: 030
Create Date: 2026-12-19 00:00:00.000000

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = '031'
down_revision = '030'
branch_labels = None
depends_on = None

SHARED = ('generation_tests', 'atlas_jobs', 'autointerp_jobs')


def _user_key(table: str) -> str:
    """The name of the table's foreign key from user_id to users.id, as the database has it."""
    for key in sa.inspect(op.get_bind()).get_foreign_keys(table):
        if key['constrained_columns'] == ['user_id'] and key['referred_table'] == 'users':
            return key['name']
    raise RuntimeError(f"{table} has no foreign key from user_id to users")


def _rekey(table: str, nullable: bool, ondelete) -> None:
    op.drop_constraint(_user_key(table), table, type_='foreignkey')
    op.alter_column(table, 'user_id', existing_type=sa.Integer(), nullable=nullable)
    op.create_foreign_key(f'{table}_user_id_fkey', table, 'users', ['user_id'], ['id'], ondelete=ondelete)


def upgrade() -> None:
    op.add_column('users', sa.Column('deletion_requested_at', sa.DateTime(), nullable=True))
    op.add_column('users', sa.Column('deleted_at', sa.DateTime(), nullable=True))
    for table in SHARED:
        _rekey(table, nullable=True, ondelete='SET NULL')


def downgrade() -> None:
    bind = op.get_bind()
    for table in SHARED:
        orphans = bind.execute(sa.text(f"SELECT count(*) FROM {table} WHERE user_id IS NULL")).scalar()
        if orphans:
            raise RuntimeError(
                f"031: {orphans} rows of {table} have no author (their account was deleted); "
                "user_id can't be NOT NULL again while they exist"
            )
    for table in SHARED:
        _rekey(table, nullable=False, ondelete=None)
    op.drop_column('users', 'deleted_at')
    op.drop_column('users', 'deletion_requested_at')
