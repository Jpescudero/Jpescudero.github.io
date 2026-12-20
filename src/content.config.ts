import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';

const projects = defineCollection({
  loader: glob({ pattern: '**/*.{md,mdx}', base: './src/content/projects' }),
  schema: z.object({
    title: z.string(),
    subtitle: z.string().optional(),
    summary: z.string(),
    date: z.coerce.date(),
    featured: z.boolean().default(false),
    status: z.enum(['finished', 'completed', 'in-progress', 'coming-soon']).default('finished'),
    domain: z.string().default('Fluid Mechanics & Scientific Computing'),
    tags: z.array(z.string()).default([]),
    coverImage: z.string(),
    coverAlt: z.string(),
    repoUrl: z.url().optional(),
    notebookUrl: z.url().optional(),
    demoUrl: z.url().optional(),
    metrics: z
      .array(
        z.object({
          label: z.string(),
          value: z.string(),
        })
      )
      .default([]),
    interactiveLab: z
      .object({
        id: z.string(),
        title: z.string(),
        description: z.string(),
        phase: z.enum(['planned', 'live']).default('planned'),
        engine: z.enum(['plotly-json', 'echarts-json', 'pyodide', 'ts-solver']).default('plotly-json'),
        datasetPath: z.string().optional(),
        parameters: z
          .array(
            z.object({
              symbol: z.string(),
              name: z.string(),
              range: z.string(),
              unit: z.string().optional(),
            })
          )
          .default([]),
      })
      .optional(),
  }),
});

export const collections = { projects };
