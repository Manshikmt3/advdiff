import type { Metadata, Viewport } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Plume Studio",
  description: "Parallel advection–diffusion pollutant dispersion: MPI solver with a Next.js front end",
};
export const viewport: Viewport = { width: "device-width", initialScale: 1 };

// Apply the saved theme before first paint (avoids a flash). Wrapped in try/catch: storage can be unavailable.
const themeScript = `try{var t=localStorage.getItem("plume-theme");if(t==="dark"||t==="light")document.documentElement.dataset.theme=t}catch(e){}`;

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <head><script dangerouslySetInnerHTML={{ __html: themeScript }} /></head>
      <body>{children}</body>
    </html>
  );
}
