import { defineConfig } from "astro/config";
import mdx from "@astrojs/mdx";

export default defineConfig({
  base: process.env.SITE_BASE || "/",
  integrations: [mdx()],
});
