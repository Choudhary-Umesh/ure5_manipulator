# A pick-and-place order, published on /order.
string order_id   # free text, echoed in /order_status (optional)
string[] items    # item names, e.g. ["coke_can", "mustard_bottle"]; picked in this order
string tote       # destination tote model name, e.g. "tote_1"; empty = orchestrator default
