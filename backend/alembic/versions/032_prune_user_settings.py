"""Strip users.settings down to the keys the settings schema has.

PATCH /settings accepted any dict until it got a closed schema (api/schemas/settings.py), so a
row can hold retired keys (ui.theme, ui.interface, ui.default_view_mode), keys nobody defined,
and values a key no longer takes (a landing page of "/"). This keeps, of each row:

    credits.low_balance_alert       a number from 0 to 1,000,000
    credits.show_balance_in_navbar  true or false
    ui.background                   "dark", "light" or "system"
    ui.default_page                 one of the app's eight pages

and drops everything else, as the backend already does when it reads a row
(services/settings_service.py known()). Run it after that backend is live: the one before it
reads the rows whole, and accepts any key back.

Safe to run again. The downgrade is a no-op: what was stripped isn't kept, and nothing reads it.

Revision ID: 032
Revises: 031
Create Date: 2026-12-18 00:00:00.000000

"""
from alembic import op


# revision identifiers, used by Alembic.
revision = '032'
down_revision = '031'
branch_labels = None
depends_on = None

# A row's settings as they should be, from `s` (the row's settings as jsonb). A nested CASE, not
# AND, where a value is cast: only a CASE fixes the order its conditions are checked in
PRUNED = """
    jsonb_strip_nulls(jsonb_build_object(
        'credits', NULLIF(jsonb_strip_nulls(jsonb_build_object(
            'low_balance_alert',
                CASE WHEN jsonb_typeof(s #> '{credits,low_balance_alert}') = 'number' THEN
                    CASE WHEN (s #>> '{credits,low_balance_alert}')::numeric BETWEEN 0 AND 1000000
                         THEN s #> '{credits,low_balance_alert}' END
                END,
            'show_balance_in_navbar',
                CASE WHEN jsonb_typeof(s #> '{credits,show_balance_in_navbar}') = 'boolean'
                     THEN s #> '{credits,show_balance_in_navbar}' END
        )), '{}'::jsonb),
        'ui', NULLIF(jsonb_strip_nulls(jsonb_build_object(
            'background',
                CASE WHEN jsonb_typeof(s #> '{ui,background}') = 'string' THEN
                    CASE WHEN s #>> '{ui,background}' IN ('dark', 'light', 'system') THEN s #> '{ui,background}' END
                END,
            'default_page',
                CASE WHEN jsonb_typeof(s #> '{ui,default_page}') = 'string' THEN
                    CASE WHEN s #>> '{ui,default_page}' IN
                              ('/generate', '/attribution', '/circuits', '/sae', '/probes', '/geometry', '/diff', '/training')
                         THEN s #> '{ui,default_page}' END
                END
        )), '{}'::jsonb)
    ))
"""


def upgrade() -> None:
    op.execute(f"""
        UPDATE users
        SET settings = p.pruned::json
        FROM (SELECT id, {PRUNED} AS pruned FROM (SELECT id, settings::jsonb AS s FROM users) rows) p
        WHERE users.id = p.id AND users.settings::jsonb IS DISTINCT FROM p.pruned
    """)


def downgrade() -> None:
    pass
