# Alpine Water Pumping Station


<p align="center">
  <img src="./image1.jpg" height="200">
  <img src="./image3.jpg" height="200">
  <img src="./image4.jpg" height="200">
  <img src="./image5.jpg" height="200">
</p>

---

You work as a data scientist for a company operating a network of industrial water pumping stations.

Each station contains several centrifugal pumps operating continuously. An unexpected pump failure can interrupt water distribution, damage connected equipment and generate expensive emergency maintenance operations.

The company has installed sensors that periodically record operating conditions.

The maintenance department wants to anticipate failures before they occur.

They have collected historical measurements from several pumps and want to develop two predictive models:

## Model A — Predictive maintenance

Estimate whether a pump will experience a critical failure within the next 30 days.

The dataset `model_A` contains 13 measured variables and one target variable, `y_failure_within_30_days`.

Unexpected pump failures have significant financial consequences for the company. An unplanned failure is estimated to cost CH 12,000, including emergency repairs, production interruption, collateral damage and logistics.

The company also has the possibility of performing preventive inspections. Each inspection costs CH 2,400, regardless of whether a problem is subsequently identified, including production interruption.

When an inspection reveals a potential failure, the company can perform preventive maintenance at an additional cost of CH 6,000. Assume that preventive maintenance successfully prevents the anticipated failure.

The maintenance department has asked you to develop the predictive model that can support its maintenance decisions while minimizing the company's overall operating costs.


## Model B — Remaining useful life

Estimate how many operating hours remain before the pump experiences a critical failure, assuming current conditions persist.

The dataset `model_B` contains the same 13 measured variables and one target variable, `y_remaining_hours`.

The maintenance department wants to use these estimates to anticipate future maintenance requirements, plan interventions and optimize the utilization of its equipment.

## Note

* For each assignment, develop an appropriate predictive model using exclusively the 13 measured variables provided as input features. The target variable represents the outcome to be predicted and must not be used as an input feature.

* You must justify your modelling choices and evaluate the performance of your predictions on previously unseen data.

* Use different modelling approaches for the two assignments. Finally, discuss whether the predictions obtained from the two models are consistent with each other.

* Use only model types covered in class. You may combine them in a `Pipeline` or use `GridSearchCV` for hyperparameter tuning.


# Variables

* Total accumulated operating hours
* Pump age in months
* Lubricant degradation index
* Rotation speed (RPM)
* Vibration amplitude (mm/s)
* Bearing temperature (C)
* Pressure
* Flow rate m3/hours
* Load factor
* Electrical current (A)
* Voltage (V)
* Ambient temperature (C)
* Maintenance frequency (per year)

# Reminder – Submission Requirements

For the final project, presented in Week 12, please submit **one notebook containing your answers to both questions**. Make sure the notebook is in `.ipynb` format.

**Deadline: Monday, December 14, 2026, by midnight (end of Week 13).**

**Required filename:** `projet_{group}.ipynb`, replacing `{group}` with your group identifier (the identifier used when registering your group in the submission system).

For example, if your group identifier is `AB`, name your file `projet_AB.ipynb`.

## Group work (teams of two)

Each group must submit one notebook answering both questions. Students who wish to work individually may do so; in that case, they only need to answer the first question, on predicting imminent equipment failure.

Please note that the submission system only accepts group submissions. You must therefore register as a group, even if you are working alone.

## Before submitting your notebook

- Make sure your notebook runs correctly in the standard environment used for this course. Test it on the VDI virtual machines.
- Clear all cell outputs before submitting your file. We want to be able to run the notebook ourselves in a clean environment.

## Grading

The project is graded on a scale of 1 to 6, with equal weight given to the two questions.

Any valid submission is guaranteed a minimum grade of 1 for the project.

The final project accounts for two-thirds (2/3) of the overall course grade, which is rounded to the nearest quarter point (0.25).

## Assessment criteria

The notebook will be assessed according to the following criteria:

- **Scientific and methodological approach:** Following the key steps of good data science practice, as taught in the course.
- **Justification of methodological choices (in the notebook's Markdown cells):** Clearly explaining the decisions made throughout your approach, and how your observations and findings at each stage informed those decisions.
- **Evidence supporting observations:** Every observation must be supported by a figure, table, or statistics, and vice versa. Figures without explanations and claims without supporting evidence may be penalized.
- **Appropriate and effective use of tools:** Demonstrating good command of the provided libraries and technologies. Obvious anti-patterns will be penalized (for example, unnecessarily using complex methods when a simpler solution covered in class is available with the provided packages).
- **Model quality and interpretation of results:** The relevance of the chosen model and the clarity of the final analysis and interpretation. Model quality will be assessed against our reference model.

## Technical requirements and penalties

- **Non-executable notebooks:** A notebook that does not run will automatically incur a 1.5-point deduction (out of 6), and potentially more depending on the nature of the problems encountered. To avoid this, test your work on the VDI virtual machines using the standard environment provided. Use the correct VM image and avoid installing additional packages. Restart the notebook kernel and run all cells in order.
- **Late submissions:** A penalty of 0.5 points applies for each half-day (or part thereof) after the submission deadline. You will be notified immediately if your notebook is missing.
- **Academic integrity:** Each project must be the result of the work of the group submitting it. Sharing notebooks or results between groups, or attempting to copy another group's work, will be considered plagiarism and may result in severe penalties, including receiving no credit for the project.