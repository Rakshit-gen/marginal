// Closed-loop load on /offer with random known users.
//   for i in $(seq 50); do curl -s localhost:8000/offer/$i >/dev/null; done   # warm-up
//   k6 run -e VUS=16 -e ITER=10000 scripts/offer.k6.js
import http from "k6/http";
import { check } from "k6";

const BASE = __ENV.BASE || "http://localhost:8000";
const USERS = Number(__ENV.USERS || 100000);

export const options = {
  scenarios: {
    load: {
      executor: "shared-iterations",
      vus: Number(__ENV.VUS || 16),
      iterations: Number(__ENV.ITER || 10000),
      maxDuration: "10m",
    },
  },
  summaryTrendStats: ["p(50)", "p(95)", "p(99)", "max"],
};

export default function () {
  const r = http.get(`${BASE}/offer/${Math.floor(Math.random() * USERS)}`, { timeout: "5s" });
  check(r, { "status 200": (x) => x.status === 200 });
}
