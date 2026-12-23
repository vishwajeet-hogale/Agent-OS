"""outreach.resume_file: the resume the first email attached (follow-ups reuse it)

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-22
"""

import sqlalchemy as sa
from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("outreach", sa.Column("resume_file", sa.String(600), nullable=True))


def downgrade() -> None:
    op.drop_column("outreach", "resume_file")
