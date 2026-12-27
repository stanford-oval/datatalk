"""Run with python -m unittest discover -s ingestion -p test_csv_io.py."""

import csv
from io import StringIO
import unittest
from unittest.mock import Mock, patch

import pandas as pd
from psycopg2 import sql

from csv_io import array_literal, copy_frame, iter_csv_chunks


class CsvTest(unittest.TestCase):
    def test_record_crosses_chunk_boundary(self):
        data = 'id,name\n1,first\n2,"a, ""quoted""\nline"\n3,last\n'
        for processor in (None, lambda text: text.replace("first", "FIRST")):
            with self.subTest(processor=processor):
                chunks = list(iter_csv_chunks(
                    StringIO(data), 2, True, processor, ",", '"', names=["id", "name"],
                ))
                self.assertEqual([len(chunk) for chunk in chunks], [2, 1])
                self.assertEqual(pd.concat(chunks).name.tolist(), [
                    "FIRST" if processor else "first", 'a, "quoted"\nline', "last",
                ])

    def test_quotes_disabled(self):
        chunk, = iter_csv_chunks(StringIO('1|"abc"\n'), 2, False, None, "|", "")
        self.assertEqual(chunk.iloc[0, 1], '"abc"')

    def test_large_processed_field(self):
        text = "é" * 170000
        data = StringIO("id,name\n1," + text + "\n")
        chunk, = iter_csv_chunks(data, 1, True, str.upper, ",", '"', names=["id", "name"])
        self.assertEqual(chunk.iloc[0, 1], text.upper())

    def test_copy_uses_csv(self):
        cur = Mock()
        values = ['a|b', 'x\x1fy', 'a"b', r'c:\notes', 'a\r\nb', 'a\rb']
        with patch.object(sql.Identifier, "as_string", return_value='"target"'):
            copy_frame(cur, "target", pd.DataFrame({"value": values}))
        statement, output = cur.copy_expert.call_args[0]
        self.assertEqual(statement, 'COPY "target" FROM STDIN WITH (FORMAT CSV)')
        self.assertEqual(list(csv.reader(output)), [[v] for v in values])

    def test_array_quoting(self):
        self.assertEqual(array_literal(['a,b', 'a"b', 'NULL', None, 'x\\y']),
                         r'{"a,b","a\"b","NULL",NULL,"x\\y"}')
