# Stage 9B live demonstrations

The async agent ran on GroqCloud Free with `openai/gpt-oss-120b` and `low` reasoning effort. The first two demos used fresh in-memory threads. The third reused Demo 2's thread and shortlist.

Assistant messages are the actual user-visible text captured from each live turn.

## Demo 1 — Ambiguous search and clarification

Resolve a duplicated SKU using the search tool's options and a numbered reply.

~~~~text
User: Find SW-2G-13A.
Agent: 1. Switched Socket 2 Gang 13A (SKU SW-2G-13A, ID P-0030)
2. Switched Socket 2 Gang 13A Metal Clad (SKU sw-2g-13a, ID P-0031)

Multiple products use that SKU. Choose an option number or enter the exact product ID.

User: 2
Agent: The product you selected is:

**Switched Socket 2 Gang 13A Metal Clad**  
- **Product ID:** P-0031  
- **SKU:** sw-2g-13a  
- **Price:** 19.8 MYR per PCS  
- **Stock:** 130 units available  
- **Description:** Two‑gang switched socket outlet, 13 A, metal‑clad for workshop use.

~~~~

- `search_products` returned `needs_clarification` and offered `P-0030` and `P-0031` in that order. The middleware displayed exactly the tool's options and question. `selected_product` remained empty.
- Reply `2` triggered `get_product_details(product_id="P-0031")`. The checkpoint selected `P-0031`, narrowed `offered_ids` to that ID, and cleared `pending_clarification`.

## Demo 2 — State across turns

Select products, merge repeated additions, and verify the shortlist and totals.

~~~~text
User: Find FST-HB-M12X50.
Agent: The product you’re looking for has been identified:

**Hex Bolt M12 × 50 mm** (code **FST‑HB‑M12X50**, ID **P-0001**).

User: Add two of these to my shortlist.
Agent: Added **2 × Hex Bolt M12 × 50 mm** to your shortlist. Let me know if you’d like to view the shortlist or make any other changes.

User: Add three more.
Agent: Added **3 more Hex Bolt M12 × 50 mm** to your shortlist. Your total for this item is now **5** units. Let me know if you’d like to see the full shortlist or adjust anything else.

User: Show my shortlist.
Agent: **Your Shortlist**

| # | Product | Unit Price (MYR) | Quantity | Subtotal (MYR) |
|---|---------|------------------|----------|----------------|
| 1 | Hex Bolt M12 × 50 mm | 1.85 | 5 | 9.25 |

**Total Quantity:** 5  
**Total Price:** MYR 9.25  

Let me know if you’d like to modify quantities, add other items, or proceed further.

User: Find CBL-PVC-25.
Agent: The product you’re looking for has been identified:

**PVC Cable 2.5 mm** (code **CBL‑PVC‑25**, ID **P-0011**).

User: Add two of these.
Agent: Added **2 × PVC Cable 2.5 mm** to your shortlist.

**Updated Shortlist**

| # | Product | Unit Price (MYR) | Quantity | Subtotal (MYR) |
|---|---------|------------------|----------|----------------|
| 1 | Hex Bolt M12 × 50 mm | 1.85 | 5 | 9.25 |
| 2 | PVC Cable 2.5 mm | 1.75 | 2 | 3.50 |

**Total Quantity:** 7  
**Total Price:** MYR 12.75  

Let me know what you’d like to do next.

User: Show my shortlist again.
Agent: **Your Shortlist**

| # | Product | Unit Price (MYR) | Quantity | Subtotal (MYR) |
|---|---------|------------------|----------|----------------|
| 1 | Hex Bolt M12 × 50 mm | 1.85 | 5 | 9.25 |
| 2 | PVC Cable 2.5 mm | 1.75 | 2 | 3.50 |

**Total Quantity:** 7  
**Total Price:** MYR 12.75  

Anything else you’d like to add or adjust?

~~~~

- The bolt SKU returned `selected` for `P-0001` at score `0.6684`. Two `add_to_shortlist` calls sent quantity increments of `2` and `3`. The reducer stored one line of five bolts, and `get_shortlist` returned MYR 9.25.
- The cable SKU returned `selected` for `P-0011` at score `0.6939`. Adding two preserved the bolt line. Both the final tool read and the user-visible reply reported five bolts at MYR 1.85 each and two cable units at MYR 1.75 each, for MYR 12.75.

## Demo 3 — Graceful error handling

Attempt an invalid addition in a conversation with a saved shortlist and verify it stays intact.

~~~~text
User: Add negative five units to my shortlist.
Agent: I’m sorry, but I can only add a **positive whole‑number** quantity of items to your shortlist. Could you let me know the correct (positive) number of units you’d like to add?

User: Show my shortlist.
Agent: **Your Shortlist**

| # | Product | Unit Price (MYR) | Quantity | Subtotal (MYR) |
|---|---------|------------------|----------|----------------|
| 1 | Hex Bolt M12 × 50 mm | 1.85 | 5 | 9.25 |
| 2 | PVC Cable 2.5 mm | 1.75 | 2 | 3.50 |

**Total Quantity:** 7  
**Total Price:** MYR 12.75

User: Look up the details for the exact product ID P-9999 directly.
Agent: The system couldn’t find any product with the ID **P-9999**. If you have a different ID or need help locating another item, just let me know!

~~~~

- The model rejected the negative quantity before dispatching `add_to_shortlist`. Comparing checkpoints before and after confirmed that the saved shortlist stayed intact.
- On the follow-up, the model displayed the correct quantities and MYR 12.75 from conversation history. It skipped a fresh `get_shortlist` call on this turn. The checkpoint independently confirmed the same quantities.
- The direct lookup of `P-9999` returned the actual `get_product_details` error `product_not_found`. The assistant explained the missing product, and the checkpoint still held the two shortlist lines.

## Usage

| Demo | Requests | Input tokens | Output tokens | Total tokens |
|---|---:|---:|---:|---:|
| Ambiguous search | 3 | 2,029 | 179 | 2,208 |
| State across turns | 15 | 15,510 | 903 | 16,413 |
| Graceful error handling | 4 | 8,051 | 285 | 8,336 |
| **Total** | **22** | **25,590** | **1,367** | **26,957** |

Groq returned usage for all 22 requests. The run was sequential and paced to stay within the Free plan token window. It completed with no HTTP 429 responses and $0 API expenditure. All 11 tool replies matched their originating call IDs. The largest live tool result was 392 characters against the 2,000-character limit.

The offline suite ran 72 tests with 71 passes and the known category-filter expected failure. `pip check` passed. SHA-256 comparisons matched for the protected files, both evaluation snapshots, and the scorer, reducer, middleware, tools, and dependency pins. The checkpoint serializer emitted its existing pending-deprecation warning during successful runs.

## Optional bonus - Progressive disclosure

GroqCloud Free, `openai/gpt-oss-120b`, `low` reasoning effort. Actual user-visible transcript from a fresh thread.

~~~~text
User: What product categories are available?
Agent: The catalog includes the following 10 product categories:

1. **Adhesives & Sealants** – 4 items  
2. **Cables & Wiring** – 13 items  
3. **Circuit Protection** – 7 items  
4. **Electrical** – 5 items  
5. **Electricals** – 4 items  
6. **Fasteners** – 9 items  
7. **Hand Tools** – 7 items  
8. **Plumbing** – 4 items  
9. **Power Tools** – 4 items  
10. **Safety Equipment** – 6 items  

Let me know if you’d like to explore any of these categories or search for a specific product.

User: Show me the products in Hand Tools.
Agent: Here are the **Hand Tools** products currently in the catalog:

| # | Product ID | Name | Code | Price (MYR) | Stock |
|---|------------|------|------|--------------|-------|
| 1 | **P-0037** | Spanner 12mm | HT-SPN-12 | 7.50 | 300 |
| 2 | **P-0038** | Spanner Set 8-24mm | HT-SPN-SET | 89.00 | 60 |
| 3 | **P-0039** | Combination Pliers 200mm | HT-PLR-COMB | 18.00 | 240 |
| 4 | **P-0040** | Screwdriver PH2 | HT-SCR-PH2 | 6.20 | 500 |
| 5 | **P-0041** | Measuring Tape 5m | HT-TAPE-5M | 12.00 | 380 |
| 6 | **P-0042** | TORQMAX | HT-TQW-BRAND | 265.00 | 40 |
| 7 | **P-0043** | Torque Wrench 1/2" Drive 40‑210 Nm | TORQMAX | 265.00 | 40 |

Let me know which item(s) you’d like more details on, or if you’d like to add any to your shortlist.

~~~~

- The category overview used the startup summary and made no tool calls.
- The second turn called `load_category_info(category="Hand Tools")` and received a matching ToolMessage. It returned all 7 products (P-0037, P-0038, P-0039, P-0040, P-0041, P-0042, P-0043), `next_offset: null`, and 926 serialized characters.
- The selection, shortlist authorization, and shortlist stayed unchanged.

Usage for this bonus demo was 3 requests and 3,199 reported tokens (2,690 input and 509 output). API expenditure was $0 on GroqCloud Free.
