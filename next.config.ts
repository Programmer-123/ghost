import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  devIndicators: false,
  cacheComponents: true,
  partialPrefetching: true,
  // `npm run dev:phone`: a phone on the same Wi-Fi or hotspot opens this Mac's address, and without this Next.js
  // blocks the page's scripts, so its buttons do nothing (seen on aryan's iPhone, 16 Dec). Private addresses only,
  // and only the development server reads it.
  allowedDevOrigins: ["192.168.*.*", "10.*.*.*", "172.20.10.*", "*.local"],
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
