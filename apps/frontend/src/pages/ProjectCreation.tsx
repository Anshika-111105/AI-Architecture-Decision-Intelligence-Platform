import { useForm } from 'react-hook-form'
import { zodResolver } from '@hookform/resolvers/zod'
import { z } from 'zod'
import { useNavigate } from 'react-router-dom'
import { useCurrentProject } from '../features/projects/useCurrentProject'

const projectSchema = z.object({
  name: z.string().trim().min(2, 'Give the project a name (at least 2 characters)'),
  description: z.string().optional(),
})
type ProjectForm = z.infer<typeof projectSchema>

export default function ProjectCreation() {
  const { project, projects, createProject, selectProject, isLoading, error } = useCurrentProject()
  const navigate = useNavigate()
  const {
    register,
    handleSubmit,
    formState: { errors },
  } = useForm<ProjectForm>({ resolver: zodResolver(projectSchema) })

  const onSubmit = async (values: ProjectForm) => {
    try {
      await createProject.mutateAsync(values)
      navigate('/requirements')
    } catch {
      /* the error is shown below from createProject.error */
    }
  }

  return (
    <div className="max-w-xl">
      <h1 className="text-2xl font-semibold">Project Creation</h1>
      <p className="mt-2 text-slate-600">A project holds your requirements, architectures and experiments.</p>

      {error && <p role="alert" className="mt-4 text-sm text-red-600">Could not load your projects: {error.message}</p>}
      {isLoading && <p className="mt-4 text-sm text-slate-600">Loading your projects...</p>}
      {project && (
        <p className="mt-4 rounded border border-slate-200 bg-white px-4 py-2 text-sm">
          Current project: <strong>{project.name}</strong>. Creating a new one makes it the current project.
        </p>
      )}
      {projects.length > 1 && (
        <div className="mt-4">
          <label htmlFor="switch" className="block text-sm font-medium">Switch to another project</label>
          <select id="switch" value={project?.id ?? ''} onChange={(e) => selectProject(e.target.value)} className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2">
            {projects.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
          </select>
        </div>
      )}

      <form onSubmit={handleSubmit(onSubmit)} className="mt-6 space-y-4" noValidate>
        <div>
          <label htmlFor="name" className="block text-sm font-medium">Project name</label>
          <input id="name" {...register('name')} className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2" />
          {errors.name && <p role="alert" className="mt-1 text-sm text-red-600">{errors.name.message}</p>}
        </div>
        <div>
          <label htmlFor="description" className="block text-sm font-medium">Description (optional)</label>
          <textarea id="description" rows={3} {...register('description')} className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2" />
        </div>
        {createProject.isError && <p role="alert" className="text-sm text-red-600">Could not create the project: {createProject.error.message}</p>}
        <button type="submit" disabled={createProject.isPending} className="rounded bg-slate-900 px-4 py-2 text-white hover:bg-slate-700 disabled:opacity-50">
          {createProject.isPending ? 'Creating...' : 'Create project'}
        </button>
      </form>
    </div>
  )
}