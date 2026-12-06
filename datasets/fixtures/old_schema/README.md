# Records of older schemas, for tests

Inputs of test fixtures that the current code cannot make.

- `schema11_record.h5` (139 KB): one short host survey of gene `gA` of the
  four-taxon test framework, written by the schema-11 build. The tests use it
  to check that this build refuses a schema-11 file and names the commit that
  reads it. The `schema11_record` fixture in `tests/conftest.py` gives the
  recipe that makes it again.
