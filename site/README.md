# Breast MRI Radiomics study site

This is a local review copy of an unpublished study. The Astro project contains a study summary, selected aggregate figures from the manuscript, and an HTML version of the supplementary tables. The Word files are outside the site's public assets.

Requires Node.js 24 or later. Run from this directory:

```sh
npm ci
npm run dev
```

Open http://localhost:4321. Run `npm run build` to check and build the static site. Set `SITE_BASE=/repository-name` when testing a GitHub Pages project subpath.

Adapted from [Academic Project Astro](https://github.com/RomanHauksson/academic-project-astro-template). Adapted template code is available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The manuscript text, study figures, and supplementary data are separate research content for local review.

## Teaser image

`public/images/reader-workstation.webp` was generated with the built-in ImageGen tool and prepared for the site's wide image slot.

> Generate a wide 16:9 photorealistic editorial photograph for an academic breast MRI radiomics project website. In a real hospital radiology reading room, two radiologists in muted professional clothing are seen from behind and in three-quarter profile reviewing two diagnostic monitors with subtle illustrative grayscale axial breast MRI slices and thin, understated teal and amber contour outlines indicating independent lesion delineation. Keep the people and screens in balance, with professional posture, physically plausible workstations, soft slate-blue ambient light, and restrained contrast. The photo should read as a candid academic medical editorial, with believable camera depth and texture. Monitor images are generic synthetic illustrations. No identifiable patients, identifiers, text, logos, study numbers, graphs, or watermarks. Subjects should remain visible in a shallow landscape crop.
