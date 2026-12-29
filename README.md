# ID2223-Semantic-Course-Search-Engine

## Launch

*To launch, you need to install Docker!*

1. Navigate to the same folder as this README.md file is located via the terminal
2. Run the following command:
```
docker compose up -d --build; docker container ls | grep id2223
```

If changes are done to the code, these may automatically show if setup correctly. If not, simply rerun the provided command. This will take already running containers into concideration (no need to stop old ones), and print out the running containers afterwards.

## Evaluation Branch

As multiple issues with collected dataset and evaluation was detected in the end, Cursor was used to quickly fix these issues before running evaluation. To run that version, go to branch called "cursor-adjustments".
