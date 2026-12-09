// Every data file is static JSON written by dashboard/export_data.py and
// committed back to the repo by the Actions workflows -- a plain fetch
// against this build's own /data/ folder, nothing dynamic.
const BASE = import.meta.env.BASE_URL + "data/";

export async function loadData(name) {
  try {
    const res = await fetch(`${BASE}${name}.json`, { cache: "no-cache" });
    if (!res.ok) return null;
    return await res.json();
  } catch {
    return null;
  }
}

export function formatRelative(iso) {
  if (!iso) return "—";
  const then = new Date(iso).getTime();
  const diffMin = Math.round((Date.now() - then) / 60000);
  if (diffMin < 1) return "just now";
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffHr = Math.round(diffMin / 60);
  if (diffHr < 48) return `${diffHr}h ago`;
  return `${Math.round(diffHr / 24)}d ago`;
}

export function formatDateTime(iso) {
  if (!iso) return "—";
  return new Date(iso).toLocaleString(undefined, {
    month: "short", day: "numeric", hour: "2-digit", minute: "2-digit",
  });
}
