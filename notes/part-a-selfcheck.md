# Part A self-check (PLAN.md A7)

Closed book, 10 minutes, no notes. Score **__/10** before looking anything up.
The plan's rule: miss more than two → re-read that section, do not go to Part B.

1. Why is decode memory-bandwidth-bound while prefill is compute-bound?
   **Answer:**

2. Mistral-7B, 24 GB GPU, 2k tokens per request: roughly how many concurrent requests, and why?
   **Answer:**

3. What exactly does PagedAttention eliminate, and what does it *not* eliminate?
   **Answer:**

4. What is the scheduling unit in continuous batching, and what does that buy you?
   **Answer:**

5. Why does a bigger batch raise throughput but worsen TTFT?
   **Answer:**

6. Which single metric tells you the queue is growing?
   **Answer:**

7. KV usage is 0.95 and `waiting` is 40. Name two levers and one thing that will not help.
   **Answer:**

8. What does `--max-model-len 32768` cost you on a 24 GB card?
   **Answer:**

9. Why can a 32k-token prompt ruin the p99 of everyone else, and what bounds it?
   **Answer:**

10. What is `vllm:request_success_total{finished_reason="abort"}` telling you about your client?
    **Answer:**

---

Score: **__/10** — date: ____ — sections to re-read: ____
