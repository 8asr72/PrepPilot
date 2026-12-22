"""Generate sample technical interview PDFs across all 7 core subjects + sample resume."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pymupdf as fitz  # PyMuPDF

SAMPLE_STUDY_DOCS: list[tuple[str, str, list[str]]] = [
    (
        "DBMS",
        "DBMS_Transactions_Normalization.pdf",
        [
            (
                "DBMS Lecture Notes - Transactions and ACID Properties\n\n"
                "A database transaction is a logical unit of work consisting of one or more read/write operations. "
                "To ensure reliability under failures and concurrent execution, relational DBMS engines enforce ACID properties.\n\n"
                "Atomicity guarantees all-or-nothing execution: either every operation in the transaction commits, "
                "or all partial effects are rolled back using undo logs.\n"
                "Consistency ensures every committed transaction moves the database from one valid state to another, "
                "preserving integrity constraints, primary keys, and foreign keys.\n"
                "Isolation ensures concurrent transactions execute without interfering with each other, appearing as if run serially. "
                "SQL isolation levels are Read Uncommitted, Read Committed, Repeatable Read, and Serializable.\n"
                "Durability guarantees that once a transaction commits, its updates survive power loss or crashes via Write-Ahead Logging (WAL)."
            ),
            (
                "DBMS Lecture Notes - Normalization and Indexing\n\n"
                "Normalization reduces data redundancy and prevents insertion, update, and deletion anomalies.\n"
                "First Normal Form (1NF) requires atomic column values with no repeating groups.\n"
                "Second Normal Form (2NF) eliminates partial dependencies on a composite primary key.\n"
                "Third Normal Form (3NF) removes transitive dependencies where a non-prime attribute depends on another non-prime attribute.\n"
                "Boyce-Codd Normal Form (BCNF) is stricter than 3NF: for every non-trivial functional dependency X -> Y, X must be a superkey.\n\n"
                "For indexing, most relational databases use B+ Trees. A B+ Tree stays height-balanced with O(log n) lookup, "
                "stores keys in internal nodes for high fan-out, and links leaf nodes sequentially for fast range queries while minimizing disk I/O."
            ),
        ],
    ),
    (
        "OS",
        "OS_Processes_Deadlocks_Memory.pdf",
        [
            (
                "Operating Systems - Processes, Threads, and Synchronization\n\n"
                "A process is an executing program with an isolated virtual address space, file descriptors, and a Process Control Block (PCB). "
                "Threads inside the same process share the code, data, and heap segments while maintaining private stacks and CPU registers, "
                "making thread context switching much lighter than process switching.\n\n"
                "Synchronization primitives prevent race conditions on shared state. A mutex provides binary ownership locking so only the locking "
                "thread can unlock it. A counting semaphore maintains an integer value supporting signaling and bounding access to N resources.\n\n"
                "Deadlocks occur when all four Coffman conditions hold simultaneously: "
                "1) Mutual exclusion, 2) Hold and wait, 3) No preemption, and 4) Circular wait. "
                "Deadlocks can be prevented by breaking any single condition, avoided dynamically using Banker's Algorithm, or detected via wait-for graphs."
            ),
            (
                "Operating Systems - Virtual Memory, Paging, and CPU Scheduling\n\n"
                "Virtual memory paging divides virtual memory into fixed-size pages and physical RAM into frames. "
                "The CPU uses a page table to translate virtual addresses into physical frames, accelerated by the Translation Lookaside Buffer (TLB) cache.\n"
                "When a referenced page is not resident in RAM, a page fault occurs. The OS traps to the kernel, selects a victim frame if RAM is full "
                "(e.g., using LRU, Clock, or Optimal replacement), loads the page from disk, updates the page table, and restarts the instruction. "
                "Excessive page faulting is known as thrashing.\n\n"
                "CPU scheduling algorithms balance turnaround time, waiting time, response time, and fairness: "
                "FCFS, Shortest Job First (SJF), Priority Scheduling, Round Robin (using time quantum), and Multilevel Feedback Queues (MLFQ)."
            ),
        ],
    ),
    (
        "CN",
        "CN_TCP_HTTP_DNS.pdf",
        [
            (
                "Computer Networks - OSI Model and TCP Transport\n\n"
                "The OSI reference model has seven layers: Physical, Data Link, Network, Transport, Session, Presentation, and Application. "
                "TCP/IP maps these practically into Link, Internet (IP), Transport (TCP/UDP), and Application (HTTP, DNS, SSH).\n\n"
                "TCP provides reliable, ordered, connection-oriented byte streams using a three-way handshake: "
                "1) Client sends SYN with initial sequence number x. "
                "2) Server replies SYN-ACK with sequence number y and ack x+1. "
                "3) Client sends ACK with ack y+1.\n"
                "Flow control uses a sliding window advertised by the receiver, while congestion control uses slow start, congestion avoidance, "
                "fast retransmit, and fast recovery. UDP skips handshake and retransmission overhead for low-latency DNS, VoIP, and streaming."
            ),
            (
                "Computer Networks - DNS, HTTP, HTTPS, and TLS\n\n"
                "When entering a URL in a browser, DNS resolution translates the domain name into an IP address using browser/OS cache, "
                "recursive resolver, root server, TLD server, and authoritative nameserver.\n\n"
                "HTTPS secures HTTP using TLS (Transport Layer Security). During the TLS handshake, the client and server negotiate cipher suites, "
                "the server presents its digital certificate signed by a trusted Certificate Authority (CA), keys are securely exchanged via asymmetric cryptography "
                "(e.g., ECDHE), and symmetric session encryption protects subsequent HTTP messages with low overhead."
            ),
        ],
    ),
    (
        "DSA",
        "DSA_Hashing_Graphs_DP.pdf",
        [
            (
                "Data Structures and Algorithms - Hashing and Trees\n\n"
                "Hash tables map keys to array buckets using a hash function, providing O(1) average lookup, insertion, and deletion. "
                "Collisions are handled by separate chaining (linked lists or balanced trees per bucket) or open addressing "
                "(linear probing, quadratic probing, double hashing). Keeping the load factor (n / capacity) below roughly 0.75 triggers resizing "
                "and prevents degradation toward O(n) worst-case time.\n\n"
                "Binary Search Trees maintain left < root < right ordering, giving O(log n) average search when balanced (AVL or Red-Black Trees). "
                "Heaps implement priority queues supporting O(log n) push/pop and O(1) peek for top-K problems."
            ),
            (
                "Data Structures and Algorithms - Graph Traversal and Dynamic Programming\n\n"
                "Breadth-First Search (BFS) explores nodes level by level using a queue and guarantees shortest path in unweighted graphs. "
                "Depth-First Search (DFS) uses recursion or a stack and excels at cycle detection, connected components, and topological sorting.\n"
                "For weighted graphs with non-negative edges, Dijkstra's algorithm uses a min-heap priority queue to compute single-source shortest path "
                "in O((V + E) log V). Bellman-Ford handles negative edge weights and detects negative cycles.\n\n"
                "Dynamic Programming applies when a problem exhibits optimal substructure and overlapping subproblems. "
                "Top-down memoization caches recursive subproblem outputs; bottom-up tabulation fills an iterative DP table."
            ),
        ],
    ),
    (
        "Java",
        "Java_HashMap_OOP_JVM.pdf",
        [
            (
                "Java Core - OOP, equals/hashCode, and HashMap Internals\n\n"
                "Java supports Object-Oriented Programming through encapsulation, abstraction, inheritance, and polymorphism. "
                "Method overloading provides compile-time polymorphism, while method overriding enables runtime dynamic dispatch.\n\n"
                "The == operator compares object references (or primitive values), whereas equals() defines logical equality. "
                "The hashCode contract mandates that two equal objects must produce identical hash codes.\n\n"
                "In Java 8+, HashMap stores entries in an array of buckets using key.hashCode() spread bits. "
                "When multiple keys hash to the same bucket, entries form a linked list. Once a bucket reaches threshold 8 "
                "(and table capacity is at least 64), the linked list converts (treeifies) into a balanced red-black tree, improving worst-case "
                "bucket lookup from O(n) to O(log n)."
            ),
            (
                "Java Internals - JVM Memory and Multithreading\n\n"
                "JVM memory areas include the Thread Stack (method frames, local variables, references), Heap (object instances collected by G1GC/ZGC), "
                "and Metaspace (class metadata stored in native memory). Garbage collection reclaims unreachable objects using generational hypotheses "
                "(Eden, Survivor, Old regions).\n\n"
                "For concurrency, synchronized acquires an intrinsic monitor lock guaranteeing mutual exclusion and visibility; volatile ensures "
                "cross-thread visibility without atomicity; ExecutorService manages reusable thread pools; ConcurrentHashMap avoids locking the whole map."
            ),
        ],
    ),
    (
        "Python",
        "Python_GIL_Memory_Generators.pdf",
        [
            (
                "Python Internals - Mutability, References, and Generators\n\n"
                "In Python, int, float, str, and tuple are immutable, while list, dict, and set are mutable. "
                "A classic interview pitfall is mutable default function arguments: default values are evaluated once at function definition, "
                "so use None as the default and instantiate a fresh list inside the function.\n\n"
                "A shallow copy copies only the outer container and shares nested mutable references; copy.deepcopy recursively clones nested objects. "
                "Generators use yield to produce items lazily one at a time in O(1) memory, making them ideal for streaming large files or logs "
                "compared to eager list comprehensions."
            ),
            (
                "Python Concurrency - GIL, Threading, Asyncio, and Multiprocessing\n\n"
                "The Global Interpreter Lock (GIL) in CPython is a mutex ensuring only one OS thread executes Python bytecode at a time, "
                "simplifying reference-counting memory management.\n"
                "Because of the GIL, CPU-bound workloads should use multiprocessing (separate Python processes across cores) or C/Rust extensions. "
                "I/O-bound workloads benefit strongly from threading (the GIL is released during blocking I/O) or asyncio cooperative event loops "
                "for high-concurrency networking."
            ),
        ],
    ),
    (
        "SQL",
        "SQL_Joins_WindowFunctions_Indexing.pdf",
        [
            (
                "SQL Mastery - JOINs, Aggregation, WHERE vs HAVING\n\n"
                "SQL JOIN operations combine related rows across tables: INNER JOIN returns only matching rows; "
                "LEFT JOIN preserves all left rows with NULLs for unmatched right rows; RIGHT JOIN mirrors this; "
                "FULL OUTER JOIN preserves unmatched rows from both tables; SELF JOIN joins a table to itself (e.g., employee-manager hierarchies).\n\n"
                "WHERE filters individual rows BEFORE GROUP BY aggregation and cannot contain aggregate functions. "
                "HAVING filters grouped results AFTER GROUP BY aggregation (e.g., HAVING COUNT(*) > 3). "
                "Logical query execution order is: FROM -> JOIN -> WHERE -> GROUP BY -> HAVING -> SELECT -> DISTINCT -> ORDER BY -> LIMIT."
            ),
            (
                "SQL Mastery - Window Functions, CTEs, and Query Optimization\n\n"
                "Window functions compute values across a partition of rows defined by OVER (PARTITION BY ... ORDER BY ...) without collapsing rows.\n"
                "ROW_NUMBER() assigns unique sequential numbers starting at 1. "
                "RANK() assigns identical ranks to ties and leaves gaps (1, 2, 2, 4). "
                "DENSE_RANK() assigns identical ranks to ties without gaps (1, 2, 2, 3). "
                "LAG() and LEAD() inspect prior and subsequent rows for retention or delta calculations.\n\n"
                "Common Table Expressions (WITH clauses / CTEs) improve query readability and support recursive hierarchies. "
                "Indexes accelerate selective WHERE, JOIN, and ORDER BY clauses, avoiding expensive full table scans when predicates are SARGable."
            ),
        ],
    ),
]

SAMPLE_RESUME_TEXT = """Aarav Sharma
aarav.sharma@example.edu | GitHub: github.com/aarav-dev

Education
B.Tech in Computer Science and Engineering, 2026 | CGPA: 8.7/10

Technical Skills
Python, Java, SQL, PostgreSQL, SQLite, FastAPI, Streamlit, Docker, Git, Redis, PyTorch, FAISS, Sentence Transformers, NLP, RAG, Data Structures, Algorithms, Operating Systems, DBMS, REST API

Projects
PrepPilot Knowledge Assistant
- Built a Retrieval-Augmented Generation (RAG) study platform using Python, FastAPI, FAISS, BM25, and PyMuPDF to index lecture PDFs and return cited answers with page numbers.
- Improved top-5 retrieval precision by implementing Reciprocal Rank Fusion and Cross-Encoder reranking over 200+ technical notes.

Campus Placement Tracker Web App
- Developed a REST API backend with Java, Spring Boot, and PostgreSQL handling student submissions, mock scores, and analytics dashboards.
- Designed normalized relational schemas (3NF) and B-Tree composite indexes reducing leaderboard query latency by 60%.

Experience
Software Engineering Intern - CloudScale Systems (Summer 2025)
- Implemented automated pytest integration tests and GitHub Actions CI/CD pipelines for backend microservices running inside Docker containers.
- Profiled slow SQL queries using EXPLAIN ANALYZE and refactored correlated subqueries into CTEs and window functions.
"""


def _write_pdf(output_path: Path, pages_text: list[str]) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page(width=595, height=842)  # A4
        rect = fitz.Rect(50, 50, 545, 792)
        page.insert_textbox(rect, text, fontsize=11, fontname="helv", align=0)
    doc.set_metadata({})
    doc.save(str(output_path), no_new_id=True, garbage=4, deflate=True)
    doc.close()
    return output_path


def generate_sample_pdfs(output_dir: Path) -> dict[str, Any]:
    """Create sample study PDFs for all 7 core subjects and a sample resume PDF."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    study_docs: list[tuple[str, Path]] = []
    for subject, filename, pages in SAMPLE_STUDY_DOCS:
        pdf_path = _write_pdf(output_dir / filename, pages)
        study_docs.append((subject, pdf_path))

    resume_path = _write_pdf(output_dir / "Sample_Resume_Aarav_Sharma.pdf", [SAMPLE_RESUME_TEXT])
    return {"study_docs": study_docs, "resume_path": resume_path}


if __name__ == "__main__":
    from preppilot.api.state import AppContainer
    from preppilot.config import Settings

    cfg = Settings()
    created = generate_sample_pdfs(cfg.sample_docs_dir)
    container = AppContainer.build(cfg)
    for subj, path in created["study_docs"]:
        doc = container.ingestion.ingest_file(file_path=path, subject=subj)
        print(f"Ingested [{subj}] {doc['filename']} -> {doc['chunk_count']} chunks (dedup={doc['deduplicated']})")
    res_path = created["resume_path"]
    res = container.resumes.analyze_bytes(filename=res_path.name, content=res_path.read_bytes())
    print(f"Analyzed sample resume {res['filename']} -> {len(res['parsed'].get('technologies', []))} technologies")
