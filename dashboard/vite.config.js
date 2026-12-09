import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// GitHub Pages serves a project site at /<repo-name>/, so every asset
// reference needs that prefix in production. `npm run dev` doesn't set
// NODE_ENV=production, so the local dev server still serves from /.
export default defineConfig({
  plugins: [react()],
  base: process.env.NODE_ENV === "production" ? "/tomorrowcast/" : "/",
});
