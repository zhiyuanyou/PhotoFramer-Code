import random


def get_prompt(dataset_type, prompt_type):
    if prompt_type == "word":
        return prompt_word_dict[dataset_type]
    elif prompt_type == "sentence":
        return random.choice(prompt_dict[dataset_type])
    elif prompt_type == "distinct":
        # fixed single sentence but very distinct for each dataset type
        return prompt_distinct_dict[dataset_type]
    else:
        raise ValueError(f"Invalid prompt type: {prompt_type}")


prompt_word_dict = {
    "shift": "Shift",
    "zoomin": "Zoom-in",
    "auto_static": "Shift or zoom-in",
    "viewchange": "View change",
    "auto_dynamic": "Auto",
    "viewchange_reverse": "View change reverse",
}


prompt_distinct_dict = {
    "shift": "Shift to improve the overall look.",
    "zoomin": "Zoom in to make the image more appealing.",
    "auto_static": "Enhance the composition by shift or zoom-in refinement.",
    "viewchange": "Change the viewpoint for a better framing.",
    "auto_dynamic": "Capture with a more attractive composition.",
    "viewchange_reverse": "Change the viewpoint for a worse framing.",
}


prompt_dict = {
    "shift": [
        "Shift the framing of this scene to improve its overall composition.",
        "Shift the camera to make the scene more visually appealing.",
        "Adjust the framing by shifting to create a stronger composition.",
        "Reframe by shifting to enhance the visual composition.",
        "Shift the view to improve the image composition.",
        "Reframe by shifting to make the scene more pleasing.",
        "Refine the image composition by shifting the frame.",
        "Shift the scene to enhance the composition.",
        "Enhance the scene by shifting the camera framing.",
        "Shift the frame to create a stronger composition.",
    ],
    "zoomin": [
        "Zoom in the framing of this scene to improve its overall composition.",
        "Tighten the framing by zooming in to make the image more appealing.",
        "Zoom in to refine the composition and enhance the visual effect.",
        "Narrow the framing by zooming in for a more pleasing result.",
        "Adjust the composition by zooming in to strengthen the image.",
        "Reframe by zooming in to make the scene look more polished.",
        "Refine the composition by zooming in to simplify the frame.",
        "Enhance the image by narrowing the view with a zoom-in.",
        "Strengthen the composition by zooming in.",
        "Make the image look cleaner by zooming in on the framing.",
    ],
    "auto_static": [
        "Refine the composition through shift or zoom-in adjustments.",
        "Improve the composition by combining shift or zoom-in operations.",
        "Enhance the image composition with coordinated shift or zoom-in refinement.",
        "Adjust the framing through shift or zoom-in to achieve a better composition.",
        "Make the composition more appealing using shift or zoom-in adjustments.",
        "Refine the scene composition with gentle shift or zoom-in movement.",
        "Improve the framing by applying continuous shift or zoom-in optimization.",
        "Enhance the overall composition through integrated shift or zoom-in refinement.",
        "Adjust the frame smoothly using shift or zoom-in to strengthen composition.",
        "Refine the image framing through natural shift or zoom-in enhancement."
    ],
    "viewchange": [
        "Change the viewpoint of this scene to improve its overall composition.",
        "Make a view change to find a better shooting point and improve the composition.",
        "Perform a view change to choose a more appealing shooting spot.",
        "Select a new shooting view to create a better composition.",
        "Change the shooting view to achieve a more visually pleasing shooting point.",
        "Explore a different shooting spot to improve the overall composition.",
        "Change the shooting view to create a more effective composition.",
        "Make a view change to enhance the composition of the scene framing.",
        "Apply a view change for a more engaging and visually strong composition.",
        "Change the viewpoint to make the composition more attractive.",
    ],
    "auto_dynamic": [
        "Capture this scene with better composition.",
        "Enhance the composition of this scene.",
        "Refine the composition to make this scene more visually pleasing.",
        "Adjust the image to improve its composition.",
        "Reframe this scene to achieve a more pleasing visual composition.",
        "Refine the framing through shift, zoom-in, or view change.",
        "Improve the composition through shift, zoom-in, or viewpoint adjustment.",
        "Enhance the image composition through shift, zoom-in, and view change.",
        "Optimize the composition through shift, zoom-in, or new viewpoint exploration.",
        "Refine the scene composition through shift, zoom-in, or view change as needed.",
    ],
    "viewchange_reverse": [
        "Change the viewpoint of this scene to worsen its overall composition.",
        "Make a view change to find a worse shooting point and degrade the composition.",
        "Perform a view change to choose a less appealing shooting spot.",
        "Select a new shooting view to create a worse composition.",
        "Change the shooting view to achieve a less visually pleasing shooting point.",
        "Explore a different shooting spot to worsen the overall composition.",
        "Change the shooting view to create a less effective composition.",
        "Make a view change to weaken the composition of the scene framing.",
        "Apply a view change for a less engaging and visually weak composition.",
        "Change the viewpoint to make the composition less attractive.",
    ]
}
