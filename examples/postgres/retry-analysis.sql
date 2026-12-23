SELECT run_id, tool_name, first_seq, last_seq, failed_attempts,
       AI.EXTRACT(NULLIF(TRIM(evidence), ''), {
         'error_quote': 'Quote the exact error message from the tool result.'
       }) AS error_evidence,
       AI.MAP(NULLIF(TRIM(evidence), ''),
         'Summarize the observed tool failure in one sentence. Use only the supplied evidence.',
         80
       ) AS failure_summary
FROM candidates
ORDER BY failed_attempts DESC, run_id, first_seq;
