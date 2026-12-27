"""Read CSV records and write them using PostgreSQL's CSV protocol."""

import csv
from contextlib import ExitStack
from io import StringIO
from itertools import islice
from tempfile import SpooledTemporaryFile

import pandas as pd
from psycopg2 import sql


def iter_csv_chunks(file, chunk_size, has_header, processor, delimiter, quotechar, **options):
    """Let a single pandas parser track quoted records across chunk boundaries."""
    options.update(delimiter=delimiter, quotechar=quotechar or None,
                   quoting=csv.QUOTE_MINIMAL if quotechar else csv.QUOTE_NONE)
    with ExitStack() as stack:
        if processor is not None:
            # The hook receives raw text in blocks of physical lines. Its output
            # may end halfway through a quoted field, so parse it as one stream.
            processed = stack.enter_context(SpooledTemporaryFile(
                mode="w+", encoding="utf-8", newline="", max_size=8 * 1024 * 1024,
            ))
            if has_header:
                records = csv.reader(file, delimiter=delimiter, quotechar=quotechar or None,
                                     quoting=options["quoting"])
                next(records, None)
                has_header = False
            for lines in iter(lambda: list(islice(file, chunk_size)), []):
                processed.write(processor("".join(lines)))
            processed.seek(0)
            file_to_parse = processed
        else:
            file_to_parse = file

        with pd.read_csv(file_to_parse, header=0 if has_header else None,
                         chunksize=chunk_size, **options) as reader:
            yield from reader


def array_literal(items):
    # CSV quoting and PostgreSQL array quoting are separate layers.
    def element(value):
        if value is None:
            return "NULL"
        return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'

    return "{" + ",".join(element(item) for item in items) + "}"


def copy_frame(cur, table_name, frame):
    """Match pandas CSV quoting with PostgreSQL CSV input, including newlines."""
    output = StringIO()
    frame.to_csv(output, header=False, index=False, lineterminator="\r\n")
    output.seek(0)
    command = sql.SQL("COPY {} FROM STDIN WITH (FORMAT CSV)").format(sql.Identifier(table_name))
    cur.copy_expert(command.as_string(cur), output)
