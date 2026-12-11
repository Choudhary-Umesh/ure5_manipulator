# Progress of an order, published by the orchestrator on /order_status.
string order_id
string item       # item being handled; empty for order-level events
string state      # ACCEPTED, DETECTING, PICKING, PLACING, ITEM_DONE, ITEM_FAILED, ORDER_DONE
string message    # human-readable detail (e.g. why an item failed)
