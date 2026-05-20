"""Print row counts for the ADEPT templates and conversations tables.

Usage:
    python scripts/db_counts.py                    # uses DB_URL from .env
    python scripts/db_counts.py --template <id>    # also show conversation count for one template
"""
import argparse
import os
import sys

import psycopg2
from dotenv import load_dotenv

load_dotenv()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", help="Show conversation count for a specific template_id")
    parser.add_argument("--db-url", default=os.getenv("DB_URL"))
    args = parser.parse_args()

    if not args.db_url:
        print("DB_URL not set. Pass --db-url or define it in .env", file=sys.stderr)
        return 1

    with psycopg2.connect(args.db_url) as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM templates;")
        (n_templates,) = cur.fetchone()
        cur.execute("SELECT COUNT(*) FROM conversations;")
        (n_conversations,) = cur.fetchone()
        print(f"templates:     {n_templates}")
        print(f"conversations: {n_conversations}")

        cur.execute(
            "SELECT t.id, LEFT(t.template, 60), COUNT(c.id) "
            "FROM templates t LEFT JOIN conversations c ON c.template_id = t.id "
            "GROUP BY t.id ORDER BY COUNT(c.id) DESC;"
        )
        rows = cur.fetchall()
        if rows:
            print("\nper-template breakdown:")
            for tid, preview, count in rows:
                print(f"  {tid}  {count:>4}  {preview}")

        if args.template:
            cur.execute(
                "SELECT COUNT(*) FROM conversations WHERE template_id = %s;",
                (args.template,),
            )
            (n,) = cur.fetchone()
            print(f"\nconversations for {args.template}: {n}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
