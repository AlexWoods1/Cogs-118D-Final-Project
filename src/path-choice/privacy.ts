/**
 * Research data-privacy notice and policy for the path-choice task.
 * No institutional IRB approval number is claimed here; none is recorded in-repo.
 */

export const PRIVACY_NOTICE_SHORT =
  'This study records your route choices, response times, score, and a session ID. ' +
  'Data are used for research analysis and course reporting. Do not enter your name or other personal details beyond the Participant TSN.';

export const PRIVACY_POLICY_TITLE = 'Privacy policy';

export const PRIVACY_POLICY_BODY = [
  'What we collect. For each trial we store route options, which route you pick, moves and undos, whether the walk matched the chosen route, points earned, response times, trial settings (flash time, deadlines, conflict type), and a random client session ID. The Participant TSN you enter is stored as your session key. We do not ask for your name, email, or other contact information in this task.',
  'How we use it. Data support research and coursework analysis of path choice, complexity, and performance (including score). Aggregated summaries may appear in reports or figures. Raw session logs are not published as public personal profiles.',
  'Where it is stored. When you run the hosted task, completed and in-progress sessions are saved to a project database (Postgres via the study API). Local offline copies may also be exported by the research team. Access is limited to the study operators with admin credentials.',
  'What we do not do. This page does not sell your data or use it for advertising. It does not require a password or social login.',
  'Your choice. You may stop at any time by closing the page. Starting the task means you acknowledge this notice. Questions about data handling should go to the study contact provided by your instructor or experimenter.',
].join('\n\n');
