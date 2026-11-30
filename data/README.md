# data/

Catalog runs read two CSV files. Image paths are relative to the CSV.

`catalog.csv`

| column | example | notes |
|---|---|---|
| sku | SKU-2041 | |
| image | products/sku-2041.jpg | flat-lay or ghost mannequin, light even background |
| category | dresses | upper_body · lower_body · dresses · empty = inferred from the silhouette |
| length_class | knee | hip · knee · midi · maxi · empty = inferred from proportions |
| has_print | true | logo or graphic that must survive try-on |
| print_bbox | 210 180 420 300 | x0 y0 x1 y1 of the artwork in the product image |

`models.csv`

| column | example | notes |
|---|---|---|
| model_id | M1 | |
| image | models/m1.jpg | full-body, front, plain background |
| consent | true | jobs on a model without consent are refused |

Only use model photos with written consent for this use. Do not commit product photos you do not own.
