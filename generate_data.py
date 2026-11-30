"""Synthetic retail data for 5 stores x 60 SKUs x 120 days, with injected problems."""
import numpy as np, pandas as pd

rng = np.random.default_rng(42)
STORES = ["Bhubaneswar-Saheed Nagar", "Bhubaneswar-Patia", "Cuttack-Buxi Bazar",
          "Puri-Grand Road", "Rourkela-Civil Township"]
# category: (n_skus, price_low, price_high, perishable, daily_demand)
CATS = {"Dairy": (10, 30, 120, True, 9), "Produce": (10, 20, 90, True, 10),
        "Snacks": (12, 10, 60, False, 12), "Beverages": (10, 20, 100, False, 11),
        "Personal Care": (10, 80, 400, False, 4), "Staples": (8, 50, 300, False, 7)}
SUPPLIERS = {"Supplier-A": 0.002, "Supplier-B": 0.025, "Supplier-C": 0.002}  # B short-delivers
DAYS = 120
START = pd.Timestamp("2026-07-01")


def build_skus():
    rows, i = [], 1
    for cat, (n, lo, hi, per, dem) in CATS.items():
        for _ in range(n):
            price = round(float(rng.uniform(lo, hi)), 0)
            rows.append(dict(sku=f"SKU{i:03d}", category=cat, price=price, cost=round(price * 0.78, 1),
                             perishable=per, demand=dem * rng.uniform(0.6, 1.4),
                             supplier=rng.choice(list(SUPPLIERS))))
            i += 1
    return pd.DataFrame(rows)


def simulate():
    skus = build_skus()
    out = []
    for si, store in enumerate(STORES):
        for _, s in skus.iterrows():
            stock = int(s.demand * 6)
            for d in range(DAYS):
                date = START + pd.Timedelta(days=d)
                demand = rng.poisson(s.demand * (1.3 if date.weekday() >= 5 else 1))
                opening = stock
                invoiced = int(s.demand * 8 - stock) if stock < s.demand * 3 else 0
                short = rng.binomial(invoiced, SUPPLIERS[s.supplier]) if invoiced else 0
                received = invoiced - short
                avail = stock + received
                sold = min(demand, avail)
                avail -= sold
                # ---- injected loss causes ----
                spoil_rate = 0.004 if s.perishable else 0
                if si == 2 and s.perishable:                 # Store 3: poor cold chain / overstock
                    spoil_rate = 0.06
                spoil = min(avail, rng.binomial(avail, spoil_rate)) if spoil_rate else 0
                avail -= spoil
                theft_mu = 0.02 if s.category == "Personal Care" else 0.003
                if si == 1 and s.category == "Personal Care":  # Store 2: theft hotspot
                    theft_mu = 0.9
                theft = min(avail, rng.poisson(theft_mu))
                avail -= theft
                damage = min(avail, rng.poisson(0.03))
                avail -= damage
                miss_rate = 0.10 if (si == 3 and s.category in ("Snacks", "Beverages")) else 0.003
                missed = rng.binomial(sold, miss_rate)         # Store 4: POS scan errors
                pos_sold = sold - missed
                rec_waste = int(round(0.4 * spoil)) + int(round(0.5 * damage))
                physical = avail
                expected = opening + invoiced - pos_sold - rec_waste
                comps = dict(supplier=short, spoilage=spoil - int(round(0.4 * spoil)),
                             theft=theft, billing=missed, damage=damage - int(round(0.5 * damage)))
                true_cause = max(comps, key=comps.get) if sum(comps.values()) > 0 else "none"
                out.append(dict(date=date, store=store, sku=s.sku, category=s.category,
                                supplier=s.supplier, price=s.price, cost=s.cost, perishable=s.perishable,
                                opening=opening, invoiced_qty=invoiced, received_qty=received,
                                pos_sold=pos_sold, recorded_wastage=rec_waste,
                                expected_close=expected, physical_close=physical,
                                near_expiry_qty=(int(max(0, round(spoil * rng.uniform(.8, 1.2) + rng.poisson(.15))))
                                                 if s.perishable else 0),
                                void_count=int(rng.poisson(missed * 0.7 + 0.15)),
                                night_flag=int(rng.random() < (0.7 if theft > 0 else 0.1)),
                                true_cause=true_cause))
                stock = physical
    return pd.DataFrame(out)


if __name__ == "__main__":
    df = simulate()
    df.to_csv("retail_data.csv", index=False)
    print(df.shape, "-> retail_data.csv")
