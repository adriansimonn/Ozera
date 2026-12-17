"""Count what every user already stores against their storage limit.

probes.bytes and assistant_messages.bytes: what each row takes (its weights and its JSON),
backfilled here and written by the backend from now on. probes.source_run_id: the stored sweep
a probe was saved from.

storage_usage gets what exists today: chat and probe bytes (Postgres bytes count 12.5 times),
the custom model's file and the uploaded SAE (at file size; an existing SAE upload's size is
taken from its dimensions, and an existing dataset's is read from the volume the first time
its owner lists it). counted_bytes is their sum. No bonus is granted: an account that is over
its limit keeps everything it has and can't save more until it deletes or buys credits.

Revision ID: 029
Revises: 028
Create Date: 2026-12-16 00:00:00.000000

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = '029'
down_revision = '028'
branch_labels = None
depends_on = None

# The limit of a user with no row yet, as 027 seeded it
BYTES_PER_USD = 50_000_000
FREE_BYTES = 100_000_000
MAX_BYTES = 50_000_000_000
# A trained model's file: its parameters as float32 (nano 12,417,216; mini 51,213,824)
NANO_BYTES = 49_668_864
MINI_BYTES = 204_855_296
# How long an unsaved run is kept
RECENT_DAYS = 30


def upgrade() -> None:
    op.add_column('probes', sa.Column('bytes', sa.BigInteger(), server_default='0', nullable=False))
    op.add_column('probes', sa.Column('source_run_id', sa.String(64), nullable=True))
    op.add_column('assistant_messages', sa.Column('bytes', sa.BigInteger(), server_default='0', nullable=False))

    op.execute("""
        UPDATE probes SET bytes = octet_length(weights) + octet_length(normalization::text)
            + octet_length(metrics::text) + octet_length(dataset::text) + 200
    """)
    op.execute("""
        UPDATE assistant_messages SET bytes = octet_length(content::text) + COALESCE(octet_length(snapshot::text), 0)
            + COALESCE(octet_length(usage::text), 0) + COALESCE(octet_length(meta::text), 0) + 100
    """)

    # Users who signed up after 027 have no row yet
    op.execute(f"""
        INSERT INTO storage_usage (user_id, limit_bytes)
        SELECT u.id,
               LEAST({MAX_BYTES}, GREATEST({FREE_BYTES}, FLOOR({BYTES_PER_USD} * COALESCE(SUM(t.amount_usd), 0))))::bigint
                   + u.storage_bonus_bytes
        FROM users u
        LEFT JOIN transactions t ON t.user_id = u.id AND t.transaction_type = 'CREDIT_PURCHASE'
        WHERE NOT EXISTS (SELECT 1 FROM storage_usage s WHERE s.user_id = u.id)
        GROUP BY u.id
    """)

    op.execute(f"""
        UPDATE storage_usage s SET
            chat_bytes = COALESCE((
                SELECT SUM(m.bytes) FROM assistant_messages m JOIN assistant_chats c ON c.id = m.chat_id WHERE c.user_id = s.user_id
            ), 0),
            probe_bytes = COALESCE((SELECT SUM(p.bytes) FROM probes p WHERE p.user_id = s.user_id), 0),
            model_bytes = COALESCE((SELECT SUM(m.file_size_bytes) FROM uploaded_models m WHERE m.user_id = s.user_id), 0)
                + COALESCE((
                    SELECT MAX(CASE WHEN j.model_config = 'mini' THEN {MINI_BYTES} ELSE {NANO_BYTES} END)
                    FROM training_jobs j WHERE j.user_id = s.user_id AND j.status = 'COMPLETED'
                ), 0),
            sae_bytes = COALESCE((
                SELECT SUM((2 * e.d_input::bigint * e.d_hidden + e.d_input + e.d_hidden) * 4)
                FROM user_external_saes e WHERE e.user_id = s.user_id AND e.source = 'user_upload'
            ), 0)
    """)
    # Everything counted: Postgres bytes 12.5 times (in whole bytes, as the backend counts them), files once
    op.execute("""
        UPDATE storage_usage SET counted_bytes = (chat_bytes + probe_bytes) * 25 / 2 + model_bytes + sae_bytes + dataset_bytes
    """)


def downgrade() -> None:
    # The code before this can't save a run: saved ones go back among the unsaved, kept for the
    # rest of their 30 days and at least a day, so that none is left that never expires
    op.execute("""
        UPDATE storage_usage s SET recent_bytes = recent_bytes + COALESCE((
            SELECT SUM(r.bytes) FROM runs r WHERE r.user_id = s.user_id AND r.pinned AND r.status = 'stored'
        ), 0)
    """)
    op.execute(f"""
        UPDATE runs SET pinned = false, expires_at = COALESCE(
            expires_at, GREATEST(created_at + interval '{RECENT_DAYS} days', (now() AT TIME ZONE 'utc') + interval '1 day')
        ) WHERE pinned
    """)
    op.execute("""
        UPDATE storage_usage SET counted_bytes = 0, chat_bytes = 0, probe_bytes = 0, model_bytes = 0, sae_bytes = 0, dataset_bytes = 0,
            saved_items = 0
    """)
    op.drop_column('assistant_messages', 'bytes')
    op.drop_column('probes', 'source_run_id')
    op.drop_column('probes', 'bytes')
