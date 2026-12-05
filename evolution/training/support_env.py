"""Training-only moving support target; deployment still uses neural output alone."""
from evolution.training.feedback_env import FeedbackTrainingEnv

class SupportTrainingEnv(FeedbackTrainingEnv):
    def target(self, time):
        action, pelvis, feet = super().target(time)
        pelvis = pelvis.copy()
        left = self.physics.data.xpos[self.physics.model.body('left_ankle_roll_link').id,1]
        right = self.physics.data.xpos[self.physics.model.body('right_ankle_roll_link').id,1]
        pelvis[1] = (left+right)/2 + .85*pelvis[1]/.12*(left-right)/2
        return action, pelvis, feet
