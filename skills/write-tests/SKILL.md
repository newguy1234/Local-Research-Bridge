---
name: write-tests
description: Write unit tests for given code: real inputs, edge cases, no stubbing out the thing under test.
---

1. read_file the code; list behaviours and edge cases (empty, one item, large, wrong type, unicode, boundaries).
2. Write tests with real inputs; mock only external services (network, GPU) and say which.
3. Never weaken assertions to make a test pass. Name each test after the behaviour.
4. Output the test file and how to run it.
