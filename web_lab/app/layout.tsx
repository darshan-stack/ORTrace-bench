import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "ortrace web_lab",
  description:
    "Client-side ONNX Runtime report viewer: KPIs, timeline, layers, diff. No upload.",
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
