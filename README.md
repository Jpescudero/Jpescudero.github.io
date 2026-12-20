# Jpescudero.github.io

Personal aerospace engineering & scientific computing portfolio of **Jorge Pérez Escudero**, published at [https://jpescudero.github.io](https://jpescudero.github.io).

## Stack

- **Framework:** [Astro](https://astro.build) (latest, strict TypeScript)
- **Styling:** [Tailwind CSS v4](https://tailwindcss.com) + `@tailwindcss/typography` with persistent light/dark mode
- **Technical Content:** Astro Content Collections in **MDX** with native LaTeX math rendering (`remark-math` + `rehype-katex` + KaTeX CSS)
- **Interactive Roadmap (Phase 2):** Dedicated `InteractiveLabSlot` component and typed simulation dataset contract (`src/lib/simulations/types.ts`) ready for client-side Plotly.js / ECharts islands or Pyodide solvers
- **Deployment:** Automated GitHub Pages builds via `.github/workflows/deploy.yml` (`withastro/action@v6`)

## Local Development

```bash
# Install dependencies
npm install

# Start local development server (http://localhost:4321)
npm run dev

# Run TypeScript & Astro diagnostics
npm run check

# Build production static bundle into ./dist
npm run build

# Preview production build locally
npm run preview
```

## Project Structure

```text
.
├── .github/workflows/deploy.yml   # Official Astro GitHub Pages deployment workflow
├── public/
│   ├── cv/                        # Drop Jorge_Perez_Escudero_CV.pdf here
│   ├── images/projects/           # Local scientific figures & schematics
│   └── favicon.svg
├── src/
│   ├── components/
│   │   ├── FigureGallery.astro    # Multi-panel figure gallery with native lightbox
│   │   ├── Footer.astro
│   │   ├── Header.astro
│   │   ├── InteractiveLabSlot.astro  # Phase 2 interactive simulator mount architecture
│   │   ├── ProjectCard.astro
│   │   └── ThemeToggle.astro
│   ├── config/site.ts             # Centralized profile metadata & links
│   ├── content/projects/          # MDX engineering case studies
│   ├── content.config.ts          # Zod schema for Content Collections
│   ├── layouts/BaseLayout.astro
│   ├── lib/simulations/types.ts   # Shared schema for Phase 2 precomputed Python JSON datasets
│   ├── pages/
│   │   ├── index.astro            # Home
│   │   ├── about.astro            # About & CV
│   │   └── projects/
│   │       ├── index.astro        # Projects archive with tag filtering
│   │       └── [slug].astro       # Case study template with TOC, KaTeX & Lab slot
│   └── styles/global.css          # Tailwind v4 theme, drafting grid & KaTeX styling
├── astro.config.mjs
└── package.json
```

## Adding a New Engineering Project

1. Add figures under `public/images/projects/<project-slug>/`.
2. Create `src/content/projects/<project-slug>.mdx` following the schema in `src/content.config.ts`.
3. Use standard LaTeX math (`$...$` inline and `$$...$$` display blocks) and `<FigureGallery />` directly inside MDX.
4. Optionally define `interactiveLab` in frontmatter to expose a Phase 2 browser-simulator mount point.

## Updating Your CV PDF

Place your PDF at `public/cv/Jorge_Perez_Escudero_CV.pdf`. All CV download buttons across the site already point to `/cv/Jorge_Perez_Escudero_CV.pdf`.

## GitHub Pages Setup

In your GitHub repository **Settings → Pages → Build and deployment**, set **Source** to **GitHub Actions**. Every push to `main` will automatically build and publish to `https://jpescudero.github.io`.
