# Edit only

Limit changes to the user's prompt. Do not run project code, notebooks, scripts, builds, tests, installs, downloads, training, evaluation or validation commands unless the user explicitly requests that execution. Use file inspection and editing only. Perform Git operations such as committing or pushing only when requested. This rule takes precedence over the notebook workflow below.

# AMSTR run notebooks

Whenever you create or revise an AMSTR experiment run, place a copy of its latest standalone local execution notebook in `Running/` before handing it off. Keep the original filename, for example `Running/AMSTR_Run0_Local.ipynb`. Keep the builder, source notebook and copy synchronized by editing them directly unless regeneration is explicitly requested.

Review the copies by inspection. Report the notebook path, any settings the user needs to change and any checks left unrun. Keep previous runs and user files, including checkpoints, intact. If a destination notebook contains user edits or saved outputs, preserve those before replacing it. Keep diagnostics and Colab variants separate unless requested.
