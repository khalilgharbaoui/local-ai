#!/usr/bin/env ruby
# toolbox:
#   name: llama-timings
#   summary: Prompt-reading and writing tok/s of one model on a llama.cpp server, from the server's own timings block, plus MTP/draft acceptance; fresh prompt of a chosen size each run
#   usage: ruby llama-timings.rb BASE_URL MODEL [PROMPT_TOKENS] [RUNS]   e.g. ruby llama-timings.rb http://127.0.0.1:8090/v1 qwen4-35b-a3b-abliterated 5000 2
#   safety: read-only; sends chat requests to the given local server and prints one line per request
#   origin: opencode session 2026-12-16, Qwen4 35B-A3B setup on llama.cpp b13358
#
# Prompt-processing and writing speed of one model on a llama.cpp server, read
# from the server's own "timings" block (not wall clock), so engines that
# stream differently are not penalised.
#   ruby llama-timings.rb BASE_URL MODEL [PROMPT_TOKENS] [RUNS]
#   ruby llama-timings.rb http://127.0.0.1:8090/v1 qwen4-35b-a3b-abliterated 5000 2
# Each run sends a fresh prompt (a random nonce first, so no prompt cache is
# reused) and then a coding question that writes about 600 tokens.
require "json"
require "net/http"
require "securerandom"
require "uri"

base_url = ARGV.fetch(0)
model = ARGV.fetch(1)
prompt_tokens = Integer(ARGV.fetch(2, "5000"))
runs = Integer(ARGV.fetch(3, "2"))

FILLER = <<~TEXT.freeze
  The archive keeps every invoice for seven years. Each record has a number,
  a customer, a date, a list of lines with a quantity and a unit price, and a
  status that moves from draft to sent to paid. A credit note points back at
  the invoice it corrects and never changes the original. Totals are computed
  from the lines with exact decimals, rounded once at the end, half away from
  zero. Reports group invoices by month and by customer and show what is still
  open, what is overdue by more than thirty days, and what was written off.
TEXT

def chat(base_url, model, messages, limit)
  uri = URI("#{base_url}/chat/completions")
  body = { model: model, messages: messages, temperature: 0.6, top_p: 0.95, stream: false }
  body["max_tokens"] = limit
  http = Net::HTTP.new(uri.host, uri.port)
  http.read_timeout = 3600
  started = Time.now
  response = http.post(uri.path, JSON.generate(body), "Content-Type" => "application/json")
  raise "HTTP #{response.code}: #{response.body[0, 300]}" unless response.is_a?(Net::HTTPSuccess)
  [JSON.parse(response.body), Time.now - started]
end

def describe(label, result, wall_seconds)
  timings = result.fetch("timings", {})
  drafted = timings["draft_n"].to_i
  accepted = timings["draft_n_accepted"].to_i
  draft_note = drafted.positive? ? format(", MTP accepted %d/%d (%.0f%%)", accepted, drafted, 100.0 * accepted / drafted) : ""
  format("%-8s prompt %5d tok at %7.1f tok/s | wrote %4d tok at %5.1f tok/s%s | wall %.1f s",
         label, timings["prompt_n"].to_i, timings["prompt_per_second"].to_f,
         timings["predicted_n"].to_i, timings["predicted_per_second"].to_f, draft_note, wall_seconds)
end

filler = FILLER * (prompt_tokens * 4 / FILLER.length + 1)
filler = filler[0, prompt_tokens * 4]
question = "Write a Ruby class Invoice with lines, a total in BigDecimal, and a credit_note method, with RSpec examples. Code only."

runs.times do |run|
  nonce = SecureRandom.hex(8)
  result, wall = chat(base_url, model, [{ role: "user", content: "#{nonce}\n#{filler}\n\nSummarise the rules above in one sentence." }], 1)
  puts describe("prompt#{run + 1}", result, wall)
  result, wall = chat(base_url, model, [{ role: "user", content: "#{nonce} #{question}" }], 600)
  puts describe("write#{run + 1}", result, wall)
end
