//! Scene objects. Phase 0 has one cube plus camera and sun entries
//! so the outliner shows the real scene shape from the start.

use glam::Vec3;

/// Stable handle to a scene object. Index-based on purpose: see the
/// crate docs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ObjectId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectKind {
    Cube,
    Camera,
    SunLight,
}

#[derive(Clone, Debug)]
pub struct SceneObject {
    pub id: ObjectId,
    pub name: String,
    pub kind: ObjectKind,
    pub location: Vec3,
    pub visible: bool,
}

#[derive(Clone, Debug)]
pub struct Scene {
    objects: Vec<SceneObject>,
    pub selected: Option<ObjectId>,
}

impl Default for Scene {
    fn default() -> Self {
        Self::starter()
    }
}

impl Scene {
    /// The scene a new project opens with: cube on the grid, one
    /// camera, one sun. Same starting point as the reference apps.
    pub fn starter() -> Self {
        let objects = vec![
            SceneObject {
                id: ObjectId(0),
                name: "Cube".to_string(),
                kind: ObjectKind::Cube,
                location: Vec3::new(0.0, 0.0, 1.0),
                visible: true,
            },
            SceneObject {
                id: ObjectId(1),
                name: "Camera".to_string(),
                kind: ObjectKind::Camera,
                location: Vec3::new(7.0, -7.0, 5.0),
                visible: true,
            },
            SceneObject {
                id: ObjectId(2),
                name: "Sun Light".to_string(),
                kind: ObjectKind::SunLight,
                location: Vec3::new(4.0, -3.0, 8.0),
                visible: true,
            },
        ];
        Self {
            selected: Some(ObjectId(0)),
            objects,
        }
    }

    pub fn objects(&self) -> &[SceneObject] {
        &self.objects
    }

    pub fn get(&self, id: ObjectId) -> Option<&SceneObject> {
        self.objects.iter().find(|o| o.id == id)
    }

    pub fn get_mut(&mut self, id: ObjectId) -> Option<&mut SceneObject> {
        self.objects.iter_mut().find(|o| o.id == id)
    }

    pub fn selected_object(&self) -> Option<&SceneObject> {
        self.selected.and_then(|id| self.get(id))
    }

    /// The cube is the only mesh in Phase 0, so picking and the
    /// renderer ask for it directly.
    pub fn cube(&self) -> &SceneObject {
        self.objects
            .iter()
            .find(|o| o.kind == ObjectKind::Cube)
            .expect("starter scene always has a cube")
    }

    pub fn sun_visible(&self) -> bool {
        self.objects
            .iter()
            .find(|o| o.kind == ObjectKind::SunLight)
            .map(|o| o.visible)
            .unwrap_or(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starter_scene_has_cube_selected() {
        let scene = Scene::starter();
        assert_eq!(scene.objects().len(), 3);
        assert_eq!(
            scene.selected_object().map(|o| o.name.as_str()),
            Some("Cube")
        );
        assert_eq!(scene.cube().location, Vec3::new(0.0, 0.0, 1.0));
    }

    #[test]
    fn ids_are_unique() {
        let scene = Scene::starter();
        let mut ids: Vec<u32> = scene.objects().iter().map(|o| o.id.0).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), scene.objects().len());
    }
}
