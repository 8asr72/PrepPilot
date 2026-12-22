"""Default technical interview evaluation benchmark dataset covering all 7 core subjects."""

from __future__ import annotations

from typing import Any

DEFAULT_EVAL_CASES: list[dict[str, Any]] = [
    {
        "id": "dbms_acid",
        "subject": "DBMS",
        "question": "What are the ACID properties of database transactions and how do they ensure reliability?",
        "expected_keywords": ["atomicity", "consistency", "isolation", "durability"],
        "min_keyword_hits": 2,
    },
    {
        "id": "dbms_norm",
        "subject": "DBMS",
        "question": "How does BCNF differ from Third Normal Form (3NF) and why prevent transitive dependency?",
        "expected_keywords": ["bcnf", "3nf", "transitive", "superkey"],
        "min_keyword_hits": 2,
    },
    {
        "id": "os_deadlock",
        "subject": "OS",
        "question": "List the four Coffman conditions necessary for an operating system deadlock.",
        "expected_keywords": ["mutual exclusion", "hold and wait", "no preemption", "circular wait"],
        "min_keyword_hits": 2,
    },
    {
        "id": "os_paging",
        "subject": "OS",
        "question": "How does virtual memory paging use a TLB and handle a page fault?",
        "expected_keywords": ["tlb", "page fault", "page table", "virtual"],
        "min_keyword_hits": 2,
    },
    {
        "id": "cn_tcp",
        "subject": "CN",
        "question": "Explain the TCP three-way handshake steps SYN, SYN-ACK, and ACK.",
        "expected_keywords": ["syn", "syn-ack", "ack", "handshake"],
        "min_keyword_hits": 2,
    },
    {
        "id": "cn_dns_tls",
        "subject": "CN",
        "question": "How do DNS resolution and TLS encryption work when loading an HTTPS site?",
        "expected_keywords": ["dns", "tls", "https", "certificate"],
        "min_keyword_hits": 2,
    },
    {
        "id": "dsa_hash",
        "subject": "DSA",
        "question": "How do hash tables resolve collisions and what is their load factor impact?",
        "expected_keywords": ["chaining", "open addressing", "load factor", "collision"],
        "min_keyword_hits": 2,
    },
    {
        "id": "dsa_dp_graph",
        "subject": "DSA",
        "question": "When do you use BFS instead of DFS, and how does Dijkstra handle weighted edges?",
        "expected_keywords": ["bfs", "dfs", "dijkstra", "shortest path"],
        "min_keyword_hits": 2,
    },
    {
        "id": "java_hashmap",
        "subject": "Java",
        "question": "How does Java HashMap convert colliding bucket linked lists into red-black trees?",
        "expected_keywords": ["hashmap", "red-black", "hashcode", "equals"],
        "min_keyword_hits": 2,
    },
    {
        "id": "python_gil",
        "subject": "Python",
        "question": "What is the Python GIL and when should you choose multiprocessing over threading or asyncio?",
        "expected_keywords": ["gil", "multiprocessing", "asyncio", "cpu-bound"],
        "min_keyword_hits": 2,
    },
    {
        "id": "sql_window",
        "subject": "SQL",
        "question": "Compare RANK, DENSE_RANK, and ROW_NUMBER window functions and HAVING vs WHERE.",
        "expected_keywords": ["row_number", "dense_rank", "rank", "having"],
        "min_keyword_hits": 2,
    },
]
