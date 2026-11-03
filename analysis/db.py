"""PostgreSQL connection for MIMIC-IV and eICU-CRD. Credentials are read from environment variables."""
import os
import psycopg2


def conn(db='postgres'):
    return psycopg2.connect(host=os.environ.get('PGHOST', 'localhost'), port=int(os.environ.get('PGPORT', 5432)),
                            user=os.environ.get('PGUSER', 'postgres'), password=os.environ.get('PGPASSWORD', ''),
                            dbname={'mimiciv31': os.environ.get('MIMIC_DB', 'mimiciv31'),
                                    'eicu': os.environ.get('EICU_DB', 'eicu')}.get(db, db))
