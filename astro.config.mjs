// @ts-check
import { defineConfig } from "astro/config";
import react from "@astrojs/react";
import tailwindcss from "@tailwindcss/vite";

// Static site. The Fit Calculator calls a separate FastAPI service whose
// base URL is PUBLIC_FIT_API_BASE (see .env.example).
export default defineConfig({
  output: "static",
  trailingSlash: "always",
  integrations: [react()],
  vite: { plugins: [tailwindcss()] },
});
