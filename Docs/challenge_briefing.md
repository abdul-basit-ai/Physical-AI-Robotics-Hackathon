# Apple picking with imec: participant briefing

Source: [Notion participant briefing](https://beaded-pineapple-898.notion.site/Apple-Picking-with-imec-Participant-briefing-41bd61b47ae281e99968eaae3c8a1ff0), copied on 2026-12-03. The two reference photos on the original page are not included.

## The challenge

Teach a robotic arm to pick apples from an artificial tree while leaving the other fruit in place.

The tree uses magnetically attached apples, pears and oranges. Your team will explore how a robot can learn a physical task from human demonstrations, then apply that behaviour on the event setup. The work connects data collection, robot learning and the practical details of approaching and grasping fruit with a suction gripper.

The challenge takes you from a demonstrated action to a behaviour the robot can perform. You will explore what information the robot needs, what movements are recorded, and what changes when learned behaviour is run on physical hardware.

The broad task is selective apple picking. Detailed scoring, test conditions and final evaluation rules will be shared during the opening challenge briefing.

GPU support: Hugging Face will provide GPU support for teams working on this challenge.

## What participants will build

Your team will develop and test a picking behaviour for the supplied robotic setup. Depending on the final supported workflow, this will involve collecting demonstrations, using the existing demonstration data, or combining both.

- **Work with demonstration data:** inspect examples of picking movements and identify the information needed to learn from them.
- **Develop the picking behaviour:** use the supported learning and control tools to turn examples into robot movements.
- **Integrate with the physical setup:** connect the behaviour to the supplied robot and suction gripper.
- **Improve the behaviour:** observe how the robot approaches and grasps fruit, investigate failures and iterate.
- **Explore transfer:** understand how data recorded in a different environment can be adapted to the event setup.

Team members can contribute through data inspection, robot learning, control integration and practical experimentation.

## How demonstrations and data fit together

Learning from Demonstration starts with examples of a person performing a task through the robot's controls. Those examples provide data from which a robot behaviour can be learned.

The proposal describes a shared joystick-controlled demonstration station and an existing dataset. That dataset was recorded in a different environment. Differences in the robot, scene or recorded information will need to be understood before applying the data to the event setup.

## Suggested build workflow

1. **Inspect the setup:** understand the supported robot controls and the information available from the station.
2. **Inspect the demonstrations:** identify what observations and actions have been recorded and how they relate.
3. **Check the match to the event setup:** identify differences between the data collection environment and the robot you will use.
4. **Develop a first behaviour:** use the tested starter material to establish a simple learning and control workflow.
5. **Run and improve:** observe physical execution and use what you learn to refine the data, behaviour or integration.

This is development guidance. The exact dataset format, available sensors and supported control interface are still being confirmed. These resources are optional preparation.

## The apple-picking setup

- Suction gripper approaching fruit on the artificial tree. Photo supplied by imec.
- Robot arm with a suction gripper. Reference photo supplied by imec; final event robot models are being confirmed.

The pictures show reference setups.

## Before the event

Review an imitation-learning example and focus on the path from a recorded demonstration to a robot action. Think about what makes a demonstration useful, what you would inspect before training, and how you would investigate a behaviour that changes on the physical setup.

Use the confirmed event instructions when they are available before choosing a robot-specific installation or committing to a particular dataset format.
